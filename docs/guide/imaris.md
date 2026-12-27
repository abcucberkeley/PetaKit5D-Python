# The Imaris conversion

`petakit5d.tools.imaris_conversion_dataset` (MATLAB's `XR_imaris_conversion_data_wrapper`)
converts each dataset (a folder of TIFF files or zarr arrays) to one Imaris file. It calls
Parallel_Imaris_Writer's Python API, where MATLAB runs the converter's command line.

## Install

The conversion needs Parallel_Imaris_Writer 1.5.0 or newer, the `imaris` extra:

```
pip install "petakit5d[imaris]"
```

(From a clone, `pip install ".[imaris]"`: [install.md](install.md).)

Parallel_Imaris_Writer 1.5.0 is on PyPI as wheels for CPython 3.9 to 3.15 on Linux x86-64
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
- **Missing files:** channels with different numbers of files are refused. If each channel lacks
  another file, the numbers are equal and the time points between the two combine images of different
  times: the call warns (`petakit5d:imaris:unlikeFiles`) where the iteration, stack, tile and time
  numbers in the names tell, and converts. 1.0.0rc4 and older converted without a message. Move files
  without a counterpart in the other channel out of the folder, or add the missing ones, and convert
  again with `overwrite=True` (it removes the result folder first; without it the wrong file is
  kept). Numbers without leading zeros can also sort differently in two channels.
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
  remove them and convert again (an existing result is kept).
- **Types:** uint8, uint16, uint32 and single (float32). Other types raise before anything is
  written: convert them to uint16 or single first.
- **A box** (`input_bbox`) crops every time point and channel, TIFF and zarr alike. The files may
  then differ in size, as long as each contains the box, whatever their type.
- **`.ims` files made by PetaKit5D-Python 1.0.0rc3 or earlier** from TIFF files with a box are wrong
  if the files differ in height or width (a fault of Parallel_Imaris_Writer 1.2.0 to 1.4.0): the
  volumes of the files that differ from the first one (the first channel's first time point) are
  scrambled, the others are right. To find them: in the result folder, `parameters.json` has an
  `inputBbox` and `zarrFile` false, and `timepoints.txt` lists the files whose sizes to compare.
  Convert those datasets again with this version, after removing the old `.ims` (or with
  `overwrite=True`, which removes the whole result folder): a result that exists is kept, without a
  message that it is wrong.
- **Other files made by PetaKit5D-Python 1.0.0rc4 or earlier**, or with Parallel_Imaris_Writer 1.4.0
  or earlier (`Version` in the file's `DataSetInfo/ImarisDataSet`), can have the faults below. This
  version doesn't make them, except that an input replaced by one of the same size and type during a
  conversion can still go unnoticed (the next item, "Don't change the files"). "Measured" means that
  we saw the fault with 1.4.0, "notes" that we have it from the writer's release notes for 1.5.0
  only. Where the file itself doesn't tell, compare its volumes (`parallel_imaris_writer.read_ims`)
  with the inputs, or convert again, as above.

  In these the voxels at full resolution are wrong or missing:
  - **An input replaced or cut short while it was converted** (measured for one replaced by another
    size, number of planes or type; notes for one cut short and for a folder listing that broke off
    with a storage error): wrong or missing images. The file doesn't tell. Suspect it if an input's
    modification time is later than the `.ims`'s or shortly before it.
  - **One task per volume (1.0.0rc4 only), and an input written again between the tasks** (measured):
    old and new images mixed. The file doesn't tell; the times are a hint, as above.
  - **One task per volume (1.0.0rc4 only), and a job killed just as it ran a finished volume's task
    once more** (notes): 4 KB of that volume's part can be zeros. The file doesn't tell, and `verify`
    can pass. Suspect it if jobs of the conversion were killed or run again.
  - **A folder given twice in one dataset, the second time through a link or in another spelling**
    (measured through a link): the series is in the file twice, one after the other. The file has
    twice as many time points as there are images of a channel, and `timepoints.txt` lists each file
    under both folders.
  - **Written to a Windows share that was full or over its quota, from Linux or macOS** (notes):
    missing data. `parallelimariswriter verify` finds most of these files, not all, so convert again
    whatever was written to a share that may have been full.
  - **Two datasets of a call with one result file** (`result_dir_name="../ims"` and first files of one
    name; measured; a fault of the port, not of the writer): the `.ims` is right, but holds the first
    dataset only. The second one's folder is not in `timepoints.txt`.

  In these the voxels at full resolution are right:
  - **Chunks that other programs misread** (notes): rarely, in very noisy data, Imaris and h5py show
    wrong voxels, with no error. `verify` doesn't find it; `read_ims` of 1.5.0 reads the chunks right,
    so a difference between it and h5py (with hdf5plugin) shows them. Don't save such a file again
    with Imaris or h5repack, which would keep the wrong voxels: convert again.
  - **uint32 values of 4294967168 or more, written on Linux or Windows** (notes): they can be 0 in the
    smaller resolution levels. Look for zeros in `read_ims(f, resolution_level=1)` where the full
    resolution has such values. Convert again if you use the smaller levels.
  - **The display range** of single data with small values (measured: 0 to 1 gave the range 0 to 0),
    with NaN, infinities or values such as -3.4e38 (notes), or of uint32 and single data above
    2147483647 (notes): Imaris opens the file white, or with a senseless range. Set it in Imaris, or
    convert again.
- **Don't change the files while they are converted.** A file that is replaced by one of another
  size or type before the writer comes to it fails the conversion. With one task per volume (below)
  so does a file written again, or only touched, between the call's plan and its volume's task (told
  from its size and time; of a zarr array only its metadata file is looked at). Other changes are not
  noticed, such as a file of the same size and type in a conversion of a dataset as one task: the
  result has the images that were there when they were read, so old and new ones can be mixed, and
  time points written after the call began can be missing. If a run still writes its results, convert
  them once it has ended. An `.ims` made before that is kept by the next call: remove it first, or use
  `overwrite=True`.
- **Files whose names begin with `._`**, which macOS writes beside the files on a network share, are
  left out.

## Memory, threads and the cluster

- One dataset is one task of the job framework ([cluster.md](cluster.md)): in local mode the
  datasets one after another; on a cluster one job per dataset with `cpus_per_task` CPUs, except
  that a single dataset with `master_compute` (the default) is converted in the calling process.
  uint8 and uint16 series are converted otherwise on a cluster: by a few jobs that take one volume
  after another (next section). `task_per_volume=False` keeps to one task per dataset.
  The conversion uses the CPUs the process may run on. Parallel_Imaris_Writer's wheels bundle
  GCC's OpenMP runtime: on Linux the same file as cpp-tiff's and cpp-zarr's, so a process has one;
  on macOS and Windows a copy of its own beside theirs, which works but is a second runtime.
- The writer holds one time point of one channel at a time, plus compressed blocks waiting to
  be written. `process_block_size` (Python only) bounds the voxels of a time point held at once
  (TIFF files only along z), for data whose time points do not fit the job's memory.
- Calls from several threads of one process are safe, but the writer runs one conversion (a
  dataset's, or a volume's) at a time in a process. To convert datasets side by side, use processes
  or jobs; don't fork a process while one of its threads converts (the writer raises in the child).

## One task per volume

```python
imaris_conversion_dataset(
    "/mnt/projects/embryo_2024/DSR/",
    channel_patterns=("CamA_ch0", "CamB_ch0"),
    pixel_sizes=(0.108, 0.108, 0.108),
    zarr_file=True,
    config_file="/mnt/projects/configs/cluster_cpu.json",
)
```

`task_per_volume` (Python only) converts the volumes of a dataset as separate tasks, through
Parallel_Imaris_Writer's cluster steps. The tasks write into one file, and the result is the
one-process conversion's: the same compressed chunks, histograms, attributes and thumbnail.

| `task_per_volume` | What runs |
|---|---|
| `None` (default) | one task per volume where that is possible and pays, with few and small jobs; else one task per dataset |
| `True` | one task per volume, always; what can't be converted so raises |
| `False` | one task per dataset, as MATLAB |

**The default** converts one volume per task if the tasks are Slurm jobs (`parse_cluster`, and
Slurm is there), the data are uint8 or uint16, a dataset has two volumes or more, the result folder
takes hard links, and at least two volumes can run at once. Without Slurm, on Windows and for a
single volume it converts each dataset as one task, as before; for other data, or a folder without
hard links, it prints the reason too. The line `Imaris conversion: one task per volume (...)` and,
on a cluster, `taskPerVolume` in the result folder's `parameters.json` say which way was taken
(`[]`: a result that existed was kept).

- **A single dataset:** a call with one dataset and `master_compute` (the default) used to convert
  it in the calling process, without any job. Where Slurm is found it now submits up to 12 jobs.
  `task_per_volume=False` keeps the conversion in the calling process (if its memory allows, else
  it is one job); `parse_cluster=False` submits no job at all.
- **What it submits:** a script that asks for one job of 24 CPUs does not get a job of 24 CPUs per
  volume. A volume's job has `cpus_per_task` CPUs, at most 8 (more only where the volume's memory
  needs them, or the configuration file's `minCPUNum`). At most 12 jobs with together at most
  96 CPUs are pending or running at once, and never more than the configuration file's `maxJobNum`;
  a call with many datasets may have as many jobs and CPUs as one job per dataset takes. A job goes
  on with the volumes that no job has yet, so 400 volumes take 12 to 14 submissions (a failed job
  is submitted again). In jobs of whole nodes (`wholeNodeJob`) each job converts several volumes at
  once and gets them in batches: with 24 CPUs, 400 volumes are 15 jobs, 4 at once. With
  `master_compute` the calling process converts volumes too, if its memory allows.
- **More or larger jobs:** `task_per_volume=True` takes `cpus_per_task` and the configuration file as
  they are: one job per volume of `cpus_per_task` CPUs (24 by default: 40 volumes ask for 960
  CPUs), as many at once as `maxJobNum` allows.
- **If it doesn't work:** if the volume tasks can't run or finish for a reason that isn't the data's
  (Slurm refuses the jobs for good, the nodes don't see the result folder, jobs end without a
  message in all their tries, the writer is missing on a node, the job log folder takes no files),
  or if the first jobs (as many as run at once) have all ended without one converted volume,
  the call prints it and converts the dataset as one task, from its first volume. If most volumes of
  the dataset are converted, it first tries the others once more. An error of the data, such as a
  truncated chunk, raises as below, once each volume has had all its tries (storage that fails for a
  moment gives such an error too).
- **Without a cluster** (`parse_cluster=False`), `task_per_volume=True` converts with
  `local_worker_num` local processes at once (1: one after another in this process), each with its
  share of the CPUs.

- **Data:** uint8 and uint16, TIFF and zarr, on Linux and macOS. single (float32) data are refused:
  the voxels would be the same, but the histograms and the display range can differ. uint32
  data and Windows are refused because the writer's cluster steps do not take them.
- **Storage:** the tasks write in `<result folder>/<name>_<uuid>_<8 hex>.volumes`, so every node must
  see the result folder, on storage that takes writes to one file from several machines (POSIX, such
  as NFS) and supports hard links. The calling process then completes the file and publishes it. The
  folder is removed at the end, also after a failure.
- **A killed call:** every call has a folder of its own, also with the same `uuid`. If the calling
  process is killed, its folder stays and a new call converts every volume again. A kill just before
  the file is published also leaves the whole file under its temporary name,
  `<name>_<uuid>_<8 hex>.ims`, beside the folder. Each can be as large as the finished file: once no
  call or job on that dataset is running, find them with
  `ls -d <result folder>/*.volumes <result folder>/*_????????.ims` and remove those with that name.
- **Memory:** a task holds its volume (or a piece of `process_block_size`) and its compressed part
  in `/dev/shm`, or in the working folder where memory is short. The call asks for the volume's
  size (or the piece's, rounded up to whole blocks) + 1.15 x the volume's size + up to 8 GB per
  task (with a box, the box's size, but the first term of a TIFF file counts whole planes, which
  are read before they are cropped): Slurm jobs get more CPUs than `cpus_per_task` when that memory
  needs them, and no more local processes run than fit in half of the memory. Set
  `process_block_size` for large volumes.
- **Failures:** a volume whose job failed or was killed is converted again (the framework's
  three tries on a cluster) and writes the same bytes to the same place. If one keeps failing the
  call raises `petakit5d:imaris:notConverted` with the number of volumes missing and the first
  one's cause (also for a file that was written again before its task ran: convert again), and leaves no `.ims` of that dataset: its volumes that were converted are discarded
  with it. Datasets of the call whose volumes are all converted are finished. A volume whose job
  Slurm refuses for good counts as failed, with `sbatch`'s message as the cause. In
  local mode a volume that failed on the pool is tried once more in the calling process. A task
  killed outright can leave its compressed part (`/dev/shm/piw_part_*`) in its machine's memory. The
  next volume task there that stages its part in memory removes it; a large leftover can take the
  room that task needs, so that it works in the working folder and the leftover stays: remove it by
  hand once none of your volume tasks runs there. Where each job has a `/dev/shm` of its own, later
  jobs neither see nor remove a leftover, and clearing it is up to the cluster.

## Free space

Before anything is made, the call compares the free space of the result folder's storage with what
it will write there: the finished file, and nothing else as long as the jobs have the memory they
ask for (a volume's converted part waits in memory). If the uncompressed data could fit, that is
all. If not, it compresses samples of up to four files of each dataset with the writer and estimates
the size from them (times 8/7 for the smaller resolution levels). It raises
`petakit5d:imaris:noSpace` if less than half of the estimate is free, and warns if less than
1.25 times the estimate is. With `check_free_space=False` (Python only) it never refuses, only warns:
for storage whose free space is told wrong, or grows while the call runs.

It can't see a quota that the storage doesn't report, nor what others write meanwhile; storage that
tells no size at all isn't checked. The writer doesn't check the space itself: on storage that runs
full the conversion ends with an error and leaves no `.ims`. (With Parallel_Imaris_Writer 1.4.0 and
earlier, files written to a full Windows share from Linux or macOS could miss data without an
error: "The call" above.) To check an older file, written to storage that was full or over a quota:

```
parallelimariswriter verify file.ims
```

It takes seconds and finds missing parts from the file's metadata, as the writer does at the end of every
conversion; it doesn't decode the image data, so it doesn't find every damage. To be sure, convert again.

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
| `petakit5d:imaris:sameResult` | two different datasets of the call would be written to the same `.ims` (a `result_dir_name` such as `../ims`, and first files of one name). A dataset given twice is converted once. Two separate calls are not refused: the second finds the first one's file, keeps it and converts nothing |
| `petakit5d:imaris:badValue` | `pixel_sizes` not three positive numbers (also once written with 20 decimals, as MATLAB passes them, and as the 32-bit floats of the file: 1e-50 is refused), `block_size` or `process_block_size` not three whole numbers of at least 1, `local_worker_num` not a number, or given without `task_per_volume=True` (through `petakit5d.matlab` it is then ignored, as MATLAB ignores names it does not know) |
| `petakit5d:imaris:taskPerVolume` | `task_per_volume=True` with data that are not uint8 or uint16, or on Windows |
| `petakit5d:imaris:noSpace` | the files to write clearly don't fit in the free space, unless `check_free_space=False` ("Free space" above) |
| `petakit5d:imaris:inputFiles` | the writer's rules for the file set: a pattern without files, a file of two patterns, channels with different numbers of files, a folder given twice in one dataset (also through a link) |

A folder without any matching file gives MATLAB's warning and is skipped.

A conversion that fails anyway (a truncated chunk, a full disk) runs once wherever it runs in the
calling process (local mode, and on a cluster a single dataset with `master_compute`); as Slurm
jobs it gets the framework's three tries. The call then raises `petakit5d:imaris:notConverted`, naming
each `.ims` that was not written and its cause, in local and cluster mode alike. Only if Slurm
refuses the jobs of whole datasets for good (one job per dataset, without `task_per_volume`) does it
raise `SlurmSubmitError` instead, with `sbatch`'s message. The result folder
keeps its `parameters.json` and `parameters.mat`; there is no `.ims` and no new `timepoints.txt`
line, and the writer removes its temporary file. A conversion killed from outside (a job's time
limit) can leave the writer's `<name>_<uuid>_<8 hex>.ims` and `.ims.partial`: remove them before
converting again. If only the last steps fail after a complete conversion (appending to
`timepoints.txt`, publishing the file), the finished file is removed, and a `timepoints.txt` block
may stay. In cluster mode the Slurm check makes the job log folder (`<data path>/job_logs` when
`job_log_dir` does not exist) before the datasets are checked, as MATLAB does.

## What differs from MATLAB

MATLAB's wrapper runs the converter it bundles, Parallel_Imaris_Writer 1.1.0. The port's file is
1.5.0's. Its content (voxels, metadata, histograms, compressed chunks) is that of 1.2.0 to 1.4.0
but for the writer's version, the faults listed above ("The call", the ImageJ stacks among them), the
display range of single data where that is narrow (below about 17: 1.5.0 keeps its fraction) and, in
single and uint32 data, now and then the histograms of the smaller resolution levels. The chunks lie
in another order in the file, so compare contents, not bytes. MATLAB's wrapper writes the same but
for these when it is given 1.4.0's command line as its `converterPath`. Against the
bundled converter's files the voxels are the same, but 1.2.0 and later record the image's true
size (1.1.0 padded it to the blocks, and its histograms and thumbnail counted the padding), name
the channels after their patterns, take the time points from the file names and the start from
the first file, and write their own creator and version. MATLAB refuses a box with TIFF input, which the bundled
converter cropped wrong; the port converts it. Details: [../parity/tools.md](../parity/tools.md),
"Imaris conversion", and [../migration.md](../migration.md).
