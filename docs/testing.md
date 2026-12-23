# Testing against MATLAB: the oracle harness

The MATLAB PetaKit5D repository is the reference of the port; an oracle tree
(`PETAKIT5D_ORACLE_DIR`) is a checkout of it at the commit `ORACLE_COMMIT` names. The oracle
harness runs MATLAB and Python on the same inputs and compares their results, bit for bit unless
a case declares a tolerance. Its parts:

| Part | Where | What |
|---|---|---|
| cases | `petakit5d.testing.cases` | what MATLAB runs, what Python runs, their inputs, how to compare |
| oracle | `petakit5d.testing.oracle` | the golden store, MATLAB packs, the repo manifests, the pytest check, the command line |
| compare | `petakit5d.testing.compare` | MATLAB values in Python, value files, comparison with readable diffs, file trees |
| MATLAB side | `tests/oracle_matlab/+pkpy_oracle` | runs a pack of cases in one MATLAB session and publishes each result |
| oracle commit | `tests/oracle_matlab/ORACLE_COMMIT` | the MATLAB commit the repo's references were made with |

Three places hold MATLAB's results:

- **the golden store** (a shared folder on the cluster, `PETAKIT5D_GOLDEN_DIR`): every output
  in full, with the files a function wrote, its warnings and error. Written only by the harness.
- **manifests** in the repo, next to each test module (`test_x.py` → `test_x.oracle.json`): per
  case the SHA-256 of every output, its class and size, and small arrays and texts inline. CI
  has no MATLAB and no store; it checks the cases against the manifests (bit for bit by hash;
  the readable element-by-element diff of a large value needs the store).
- nothing else: a test never stores references of its own, with one exception, the MAT-file
  references below.

## Writing cases

```python
import numpy as np

from petakit5d.core import bbox
from petakit5d.testing import oracle
from petakit5d.testing.cases import Box, Case, In, InPath, Tree, Value, Vol, Work
from petakit5d.testing.compare import tol, tree


def crop(im, box):  # the Python side (normally the port's own function): (z, y, x), a box
    return im[bbox.box_slices(box)]


CASES = [
    Case(
        "crop_uint16_odd",  # unique in the module; no spaces or slashes
        matlab="crop3d_mex",  # the MATLAB function (feval)
        # MATLAB's arguments as MATLAB takes them; the roles say what they are
        args=[Vol(In("im")), Box([2, 3, 1, 9, 10, 7])],
        python=crop,  # or "petakit5d.tools.crop:crop_3d"; gets (z, y, x) and (z0, y0, x0, z1, y1, x1)
        out_roles=("vol",),  # the (z, y, x) result is mapped to MATLAB's (y, x, z) to compare
        inputs={"im": Value(lambda: make_volume((10, 12, 8), np.uint16))},  # MATLAB's form
    ),
]


@oracle.parametrize(CASES)
def test_matlab(case, tmp_path):
    oracle.check(case, tmp_path)
```

`oracle.parametrize` makes one test per case (pytest id = case id), marks them `oracle` (and
`gpu`, `demodata` or the case's `marks`), and registers the cases for the command line. A
`demodata` test names the dataset folders it needs (a case's follow from its `Data` inputs and
`demo_data`) and is skipped when `PETAKIT5D_DEMO_DATA` lacks one
([guide/examples.md](guide/examples.md), "Running them", has the datasets).
`oracle.check` finds the reference, runs the Python side in a fresh work folder under
`tmp_path`, compares, and fails the test with the report.

### Case fields

| Field | Meaning |
|---|---|
| `id` | unique in its module |
| `matlab` | MATLAB function name, called with `feval` (`pkg.fn` for package functions) |
| `code` | instead of `matlab`: MATLAB code that reads `in` (cell of the arguments) and `work`, and sets `out` (cell of the outputs) |
| `args` | MATLAB arguments: Python values (rules below) and placeholders |
| `nargout` | number of MATLAB outputs (default 1); `outputs` names them (default `out1`, ...) |
| `python` | the Python callable, or `"package.module:function"`; None: a reference-only case |
| `py_args`, `py_kwargs` | Python arguments (default: `args`); placeholders work here too |
| `py_out` | maps the Python result to the list of `nargout` outputs (default: the result, or the tuple it returns) |
| `out_roles` | one out role per output (`'vol'`, `'box'`, ..., None; below): each Python output in MATLAB's form before it is compared |
| `inputs` | name → `Value`, `File`, `Tree` or `Data` (below) |
| `compare` | a spec for every output, or `{output name or index: spec}` (default exact) |
| `files`, `tree` | compare the files written in the work folder (default: when the case uses `Work`, `InPath` or file inputs); `tree(...)` sets how |
| `expect_error` | MATLAB must raise (a string: with that identifier); otherwise a MATLAB error fails the test as a broken case |
| `py_error`, `error_message` | the exception classes Python may raise when MATLAB raises; compare messages too. Left out (or `Exception` itself, which names no kind), only an exception with an `identifier` attribute stands for MATLAB's error (an empty one where MATLAB's error has none) (its identifier compared with MATLAB's): any other exception fails the case, so that a bug (an `AttributeError`) never passes for MATLAB's error |
| `error_text` | `'record'` (default), or `'withheld'` for third-party MATLAB code whose message texts the repository does not keep (decided by the user on 2026-11-20): the manifest holds the identifiers of the error and the warnings with `(third-party text: withheld)` for their messages, reports never show them, and the error is compared by its identifier only, an empty one too (the Python exception's `identifier` must equal MATLAB's). Not part of the key |
| `warning_text` | `'record'` (default), or `'withheld'` for the warnings alone (decided by the user on 2026-11-21): third-party warnings in a case whose error, if it has one, keeps its text. The manifest holds each warning's identifier, an empty one too, with `(third-party text: withheld)` for its message, so their number stays, and reports never show them. Warnings are compared as `warnings` says (never by text); with `'ids'` each Python warning must also carry an `identifier` attribute, an empty one too. `error_text='withheld'` withholds the warnings' texts as well. Not part of the key. A manifest entry that keeps a text its case withholds (written before) fails the case until `orun.sh --manifest` writes it again |
| `warnings` | `'record'` (default) or `'ids'`: Python must give warnings with the same identifiers (set `identifier` on the warning). MATLAB's warnings are read from its command window text (kept as the result's `stdout.txt` and parsed again when a reference is read): identifiers are exact; messages as displayed, long ones wrapped at the window width, the last one exact. A warning issued with verbose off (MATLAB prints no "Type warning off" line) has an empty identifier unless it is the last one, which gets `lastwarn`'s |
| `helpers` | folders of MATLAB helper files (relative to the repository's root) put on MATLAB's path for the pack; part of the key |
| `device` | `'cpu'` (default), `'gpu'` or `'gpu:<model>'` (the MATLAB GPU's name must contain it) |
| `marks` | more pytest marks (`slow`, ...) |
| `demo_data` | the dataset folders in `PETAKIT5D_DEMO_DATA` that the case reads besides its `Data` inputs' (in a `Value`'s function, say): it is marked `demodata` |

### Inputs and placeholders

Inputs are made by deterministic Python functions and written once; MATLAB reads them from the
store, Python makes them again (in CI too) and the case key checks that they are the same: a
tiff or a zarr folder in a `File` or `Tree` input by its decoded content (a tiff's voxels and
tags, a zarr's voxels and metadata: `petakit5d.testing.content`), any other file by its bytes.
So a cpp-tiff or cpp-zarr version that writes the same data with other bytes keeps the keys.
**A generator must give the same output every time**: no times, uuids, random seeds from the
clock or library versions that change the data. `oracle run` makes each input twice and
refuses to run MATLAB when the content or the bytes differ (`scipy.io.savemat` writes the time
into the header, for example: overwrite it).

A MATLAB session reads each input file once, and every case gets arrays of its own (and its
own copy of a `containers.Map`): a case whose MATLAB code writes into an input in place through
a mex (`indexing4d_mex`, as `feather_blending_3d`'s fallback does) or adds a key to a map
input cannot change what the pack's later cases read. Python gets a fresh copy of each input.

| Input | Made by | MATLAB gets | Python gets |
|---|---|---|---|
| `Value(make)` | `make()` returns an array or value | the value (`In(name)`) | a copy of what `make` returned |
| `File(make, name)` | `make(path)` writes the file | a copy in the work folder named `name` (`InPath(key)`) | the same |
| `Tree(make, name)` | `make(folder)` fills the folder | a copy in the work folder named `name` (`InPath(key)`, with a trailing `/`) | the same |
| `Data(path, name, copy=True, content=False)` | existing data, `$VARIABLES` expanded | a copy in the work folder, or the path itself (`copy=False`) | the same |

`InPath(key)` names an input by its key in `inputs` and gives the path of its copy, which has
the input's `name` (`inputs={"m": File(make, "m.mat")}`: `InPath("m")` is `<work>/m.mat`), on
both sides.

`Work(sub)` is the case's work folder with a trailing `/` (and `sub`). Both sides run with the
work folder as the current folder; the files a call writes or changes there are its file
output. Paths in outputs, texts and files are compared with each side's work folder masked as
`<WORK>`.

### Python values as MATLAB arguments

| Python | MATLAB |
|---|---|
| `None` | `[]` (0x0 double) |
| `bool` | logical scalar |
| `int`, `float` | double scalar (an int beyond 2^53 is refused: use a NumPy scalar) |
| `complex` | complex double |
| `str` | char row (`''` is 0x0) |
| NumPy array or scalar | its class and shape; 1-D is a row, 0-D is 1x1; `<U1` 2-D arrays are char matrices |
| list or tuple of numbers / of bools | double / logical row |
| other lists and tuples | cell row |
| dict, dataclass, `SimpleNamespace` | 1x1 struct |
| `mcell(...)`, `mcol(values, cls)`, `mtyped(x, cls)`, `mstring(...)`, `mstruct(...)`, `mempty(cls, size)` | a cell, a column, a typed array, a string array, a struct, an empty array |

Arguments, inputs and references are in MATLAB's form: arrays `(y, x, z)` with MATLAB's sizes
(values are compared by index, not by memory layout), boxes and indices 1-based. Roles give
the Python call Python's form.

### Roles: MATLAB's form for MATLAB, Python's for Python

The port's arrays are `(z, y, x)`, C-contiguous, and its boxes `(z0, y0, x0, z1, y1, x1)`,
0-based and end-exclusive (`docs/conventions.md`). A case keeps its `args` as MATLAB takes them
and marks what an argument is; the Python call gets it converted (with `core.arrays`,
`core.bbox`, `core.axes`), and MATLAB and the case key see it unchanged:

| Role | MATLAB's argument | The Python call gets |
|---|---|---|
| `Vol(x)` | an image array `(y, x, z, ...)` | `arrays.from_matlab(x)`: `(..., z, y, x)`, C-contiguous (an image `(y, x)` as it is) |
| `Box(x)` | `[ymin xmin zmin ymax xmax zmax]` (2D `[ymin xmin ymax xmax]`), 1-based, inclusive | `bbox.box_from_matlab(x)`: `(z0, y0, x0, z1, y1, x1)` (an `Inf` end is `None`) |
| `PerAxis(x, 'yxz')`, `PerAxis(x, 'xyz')` | a per-axis vector `[y x z]` or `[x y z]` (a scalar passes) | `axes.from_yxz(x)` / `axes.from_xyz(x)`: `(z, y, x)` |
| `Index1(x)` | 1-based indices | 0-based integers |
| `Range1(x)` | `[first last]`, 1-based, inclusive | `bbox.range_from_matlab(x)`: `(start, stop)` |
| `Dim(x)`, `Dim(x, ndim)` | a dimension (1: y, 2: x, 3: z) | `axes.dim_to_axis(x, ndim)`: the NumPy axis (negative without `ndim`) |
| `LinIndex(x, size)` | 1-based linear indices into an array of MATLAB size `size` (or of the `Value` input of that name, `In(name)` or `'name'`) | the `(z, y, x)` index tuple (`arrays.matlab_index_to_zyx`) |

A role wraps a value or a placeholder (`Vol(In("im"))`) anywhere in `args`, `py_args` or
`py_kwargs` (`py_kwargs={"bbox": Box([1, 1, 1, 8, 8, 4])}` when MATLAB takes the box as a
name-value pair). `out_roles` give one out role per output; the Python result is mapped to
MATLAB's form before it is read and compared (and in CI hashed), so stored references and
manifests stay in MATLAB's form:

| Out role | Python's result | Compared as |
|---|---|---|
| `'vol'` | `(..., z, y, x)` array | `arrays.to_matlab`: `(y, x, z, ...)` |
| `'box'`, `'boxes'` | a Python box, or rows of them | `[ymin xmin zmin ymax xmax zmax]` |
| `'yxz'`, `'xyz'` | a `(z, y, x)` vector | `[y x z]`, `[x y z]` |
| `'index1'` | 0-based indices | plus 1 (an array keeps its class: double places stay double) |
| `'range1'` | `(start, stop)` | `[first last]` |
| `('dim', ndim)` | a NumPy axis | MATLAB's dimension |
| `('linindex', size)` | a `(z, y, x)` index tuple | MATLAB's 1-based linear index (`size` as for `LinIndex`) |
| `('each', role)` | a list (MATLAB's cell) | the role on each item |
| `[r1, r2]` | | `r1`, then `r2` (`['index1', 'vol']`: 0-based places along an axis of a volume) |
| `{field: role}` | a dict (MATLAB's struct) | each field by its role |
| a callable, None | | applied; unchanged |

Rules:

- **Keys do not change with roles**: the key is made from the arguments without their roles,
  so adding roles to a case needs no MATLAB run and no new manifest
  (`test_the_keys_of_cases_moved_to_roles_are_their_references` checks the harness's own).
- **New cases whose data is in Python's form** give MATLAB's form to the role:
  `Vol(arrays.to_matlab(a))`, `Box(bbox.box_to_matlab(b))`, `PerAxis(axes.to_yxz(v), 'yxz')`.
  Input generators (`Value`) return MATLAB's form, as MATLAB reads them.
- A case may still convert by hand in `py_args` and `py_out`; it gives the same result
  (`test_a_case_with_roles_equals_the_case_converted_by_hand`).
- `PyResult.raw_outputs` keeps Python's results before the out roles.
- The golden scenarios (`tests/matlab_map/test_golden.py`) give their inputs in Python's form
  (`scenario_inputs(scenario)`, with the golden store) and the out roles of their outputs
  (`ROLES[scenario]`); their stored cases go through the same roles.

### Reading Python results

A Python result is read as the MATLAB reference where Python has no counterpart, and only
there: a 1-D array or list matches a row or a column; a Python int takes the reference's
integer class if it fits; `''`, `None` and empty 1-D arrays match MATLAB's empty sizes; a list
of dicts is a struct array; a dict is a struct or a `containers.Map`; a value compared with a
MATLAB object (a saved `inputParser`) is read as that object and compared by its value, with a
note. Classes are never changed otherwise: a float64 result for a single reference is a class
difference. These rules read a result the same way with the store and with a manifest (see the
reading signature below), so a pass with the manifest means what a pass with the store means.

## Comparisons

- `exact()` (the default): class, size and every bit of every value, NaN payloads and the sign
  of zero included (MATLAB's NaN is `0xFFF8000000000000`; `np.nan` is `0x7FF8000000000000`).
- `tol(reason=..., abs=, rel=, rel_max=, ulp=, rel_l2=, max_frac=, max_count=)`: a declared
  tolerance; `reason` names the approved exception in `docs/parity/<area>.md`. A differing value
  is within it if its difference is at most the largest of `abs`, `rel` times the reference value
  and `rel_max` times the largest reference magnitude, or at most `ulp` units in the last place
  away; at most `max_count` values and a fraction `max_frac` may differ at all; the relative L2
  error is at most `rel_l2`. Class and size must still match; NaN must match NaN.
- `ignore(reason)`: not compared (a function handle, a time).
- `Custom(fn)`: `fn(ref, act)` returns a list of problems.

A report lists class, size and kind differences first, then for values: how many differ, the
first index (0-based, column-major, as MATLAB subscripts and, for arrays of 3 or more
dimensions and for any output with out role `'vol'`, as Python's 0-based `(z, y, x)` index:
`MATLAB (3,4,2) = (z, y, x) (1, 2, 3)`), the next ones, the largest absolute and relative
difference, a histogram (counts for integers, ULP distance for floats), NaN and signed-zero
categories, and hints: values in C order, axes permuted, data shifted by one along an axis, a
constant offset, a missing last slice. Nested values are named by path (`out2(3).field{2}`).

Hints name the mapping's mistakes, from the sizes alone (CI) or from the values:

| Hint | Usual cause |
|---|---|
| Python's result is MATLAB's in (z, y, x) form | out role `'vol'` missing, or `to_matlab` left out of `py_out` |
| Python's result is MATLAB's mapped once more | a volume mapped twice (out role and `to_matlab` in `py_out`), or a `(y, x, z)` argument without its `Vol` role |
| y and x swapped | x and y exchanged in an index, a per-axis vector (`'xyz'` for `'yxz'`) or a transpose |
| a box converted twice / still in Python's form | `box_to_matlab` in `py_out` besides out role `'box'`; out role `'box'` missing |
| a first-index rule taken in C order | `np.argmax` (or a first nonzero) on the `(z, y, x)` array: MATLAB's first is in its linear order (y fastest, then x, then z); search `arrays.matlab_order(vol)` (out role `('linindex', name)` names the input) |

### Files

`tree(values=, per_file={glob: spec}, ignore=[regex], ignore_vars=('t', 't1'), ignore_fields=(),
tiff_bytes=False, zarr_chunks='note', text_format=True, masks=[(regex, replacement)])`:

- names are matched with uuids and 14-digit time stamps masked; files only one side wrote,
  and files removed from the work folder, are reported, except the port's own records that
  MATLAB does not write (`compare.PORT_RECORDS`: the stitch's layout stamp
  `<name>_task_size_<k>/block_flags/layout_<digest>.txt`, parity row ST2), which are notes where
  Python wrote one in a `block_flags/` that MATLAB's run has files in, and only one there;
- a large-file call's id, `<uuid>_<8 hex>` (parity row J7), is masked as MATLAB's `<uuid>`;
- **a run's short uuids** (on Windows `get_uuid` keeps 4 characters, which only the run's own
  list tells from other names and values) are not masked everywhere but aligned with the
  reference: in the run's names, texts and values a token equal to one becomes `<uuid>` only
  where MATLAB's (36 characters, masked wherever they are) has `<uuid>` at that place, so a
  real value equal to one (a `1024` in parameters.json against the uuid `1024`) compares as
  itself, with the golden store and with a manifest alike. Against a text or value that a
  manifest keeps by its hash alone, maskings of the run's uuid tokens are tried (all, none,
  those in names after `_`, `/`, `\` or `=`, those of some of its uuids, and for a text those
  that differ from all or none in one place, two, ..., at most 1024) and the one that gives
  the hash is taken;
- **tiff**: by content (`petakit5d.testing.content`): equal bytes, else the decoded voxels and
  the tags are compared. The tags are every tag of every page but the layout ones (strip and
  tile offsets, byte counts and sizes, rows per strip, sub-IFD pointers) and those that name
  the writer (Software, DateTime, HostComputer: MATLAB's blockedImage writes Software `MATLAB
  blockedImage`), with their values (SHORT and LONG alike); a difference names the page and the
  tag (`page 0 Compression (259): MATLAB [5], Python [1]`). The byte layout (where the strips
  and IFDs sit, the page order in the file, byte order, classic TIFF or BigTIFF), which
  cpp-tiff versions write differently, is not compared: a file that differs only there is a
  note (`tiff_bytes=True`: a layout problem). A manifest keeps each tiff's SHA-256, its voxels'
  descriptor and its tags (the first page's, and the hash of every page's); one written before
  tags were kept cannot decide them, and the case is skipped in CI when the bytes differ
  (`orun.sh -M` or `oracle rekey` adds them);
- **zarr**: decoded voxels and the metadata files (`.zarray`, `.zattrs`, ...) by their JSON (a
  text that differs only in format is a note); different
  chunk-file sets with equal data are a note (`zarr_chunks='strict'`: a problem), since the
  Python writer skipped all-zero chunks with cpp-zarr 1.7.3 (with 1.8 it writes them as MATLAB
  does, unless `sparse_data` asks otherwise). A native zarr of the port (order C, shape and chunks
  `(z, y, x)`) against MATLAB's (order F, `(y, x, z)`) is compared after the mapping: the
  `.zarray` modulo the permutation of shape and chunks and the order flag (every other field
  exact; `zarray_to_matlab` gives what MATLAB writes), the chunk files by their grid indices
  permuted, the voxels mapped with `to_matlab` (a note says so); a Python zarr with MATLAB's
  shape in order C is named as a volume written without its mapping. Two zarrs of the same
  layout compare as before. A zarr the GPU decon wrote from GPU memory (nvCOMP's chunk bytes,
  `guide/gpu_io.md`) compares as any zarr: by its voxels and metadata;
- **empty results**: a tiff of no bytes or a zarr folder without files (as `save3DStack` off
  leaves) has no voxels; manifests record it as empty, two empty ones are equal and an empty one
  against a written one is a difference;
- **.mat**: the variables, decoded (MATLAB's own reading of its file; the Python side through
  SciPy for v4-v7 and h5py for v7.3), without `ignore_vars`;
- **.json** and text files: the text with masks applied (uuids, times, the work folder, the
  host); for JSON, a text difference with equal content is a format problem
  (`text_format=False`: compared by content);
- **.ims** (Imaris) by content (`testing.content.ims_content`): every group, every attribute as
  text and every dataset decoded, the `Data` volumes at their true size (`ImageSizeZ/Y/X`) by
  Parallel_Imaris_Writer's reader, or by h5py with hdf5plugin; HDF5 and the LZ4 filter write the
  same content with other bytes in each run. The start time (`RecordingDate`, the first input's
  modification time) is masked, the time points are compared as offsets from the first, and the
  writer's `Version` is left out. A manifest keeps the content's SHA-256 and every attribute and
  dataset hash, so a difference is named in CI; the store's files also give the voxel report of
  a differing volume. Without a decoder the voxels are not decided (the case is skipped);
- **png** without its time chunks; anything else byte for byte.

## Making references: `orun.sh` and `python -m petakit5d.testing.oracle`

References are made on the cluster, from the oracle tree (an immutable checkout of the MATLAB
PetaKit5D repository at the reference commit), never from a working copy. The cluster helper `orun.sh` (outside the repo, with the
cluster's own paths) snapshots your tree, submits one CPU job (a GPU job with `-g`) and runs

```
python -m petakit5d.testing.oracle run [--manifest] [--dry-run] <pytest selection>
```

there. `run` collects the cases with pytest (paths, node ids, `-k`, `-m` work as in pytest),
checks that their inputs are deterministic, puts the inputs in the store, and runs every case the
store lacks for the current oracle commit in **one MATLAB session** (a pack); each result is
published as soon as it is complete. With `--manifest` it writes the manifests of the selected
modules (`orun.sh -M` copies them into your worktree). Other commands: `manifest` (write
manifests from the store), `status` (store and manifest state of the selected cases), `rekey`
(move references made with the earlier keys by bytes to the keys by content: below),
`clean-staging --hours N` (remove leftovers of stopped sessions).

The session: `cd` to the oracle tree, `setup([])`, the pack's copy of `+pkpy_oracle` (and the
cases' `helpers`) on the path, then `pkpy_oracle.run_pack`. Each case starts as a MATLAB test
does (`rng(0, 'twister')`, the session's warning state, the decon OTF caches cleared,
`mex_fallback`'s records and the warnings it gave reset, so that a mex fallback warns in every
case as in a new session, figures closed afterwards) in a fresh work folder on local disk. MATLAB needs 4 or more CPUs (it fixes
its FFT mode at the first FFT). A session starts in about 11 to 16 s; then a small case costs
about 8 ms beyond its own compute (median; the first case of a session about 1 s more).

Typical loop:

1. write cases; `orun.sh -a <task> tests/<area>/test_x.py` makes the missing references;
2. run the tests on the cluster (`prun.sh ... 'python -m pytest tests/<area>'`): they compare
   with the store;
3. `orun.sh -a <task> -M tests/<area>/test_x.py` writes the manifest; commit it with the tests.

**The MAT-file references.** `tests/io/test_matfile.py` checks `read_mat`, `write_mat` and
`save_ascii` against the files MATLAB itself saved and against MATLAB's verdicts on loading the
files `write_mat` writes: the outputs of its case `matfile.references` (about 3 MB), which a
manifest's hashes cannot stand in for. A copy of them is committed in
`tests/io/matfile_references/`: the `.mat` and `.txt` files, the two logs and `references.json`
(the case's key, the oracle commit, MATLAB's release, each file's SHA-256, and the input files
`write_mat` wrote for that key with the zlib, h5py and HDF5 versions that wrote them).

- **Files with absolute paths are never committed.** MATLAB saves a function handle with the
  file that defined it and its own install folder (figures and other objects can hold paths
  too), as UTF-16 text (`-v6`, `-v7.3`) or compressed (`-v7`), where `strings` does not see it.
  The refresh scans every file's text (decoded as UTF-8 and UTF-16, its zlib streams inflated)
  and, in a `.mat` file, every char value read by rows and by columns (MATLAB stores a char
  matrix column by column), and withholds each file with an absolute path (Unix, UNC or drive;
  only the cases' placeholder `/mnt/projects/embryo_2024/` is allowed); `references.json`
  keeps a withheld file's SHA-256 and the hash of its element of MATLAB's output, so the copy
  is still checked in full against the manifest. Without the store, the tests that read a
  withheld file skip, saying so; with the store they read it there.
  `test_committed_references_hold_no_paths` scans the committed files the same way.
- **With the golden store** the tests read the store, and `test_committed_references` checks
  that the copy is the store's, byte for byte (withheld files by their SHA-256).
- **Without the store** they read the copy, after checking that it is for the case's key and
  that its files give the hashes of the manifest's outputs. A changed MATLAB expression, version
  list or helper, a changed set of input files, or other bytes in a `-v6` or ASCII input file
  (written without zlib or HDF5: a changed `write_mat`, `save_ascii` or case input) fails on
  every system. A key that differs only by the bytes of the `-v7` and `-v7.3` input files
  (another zlib, such as CPython 3.14's zlib-ng on Windows, or another HDF5 build; but also a
  change to how `write_mat` writes those two versions, so it is the locked job that catches
  that) fails only in the locked environment (the CI job installed from the hash-locked requirements, which sets
  `PETAKIT5D_LOCKED_ENV=1`); elsewhere the tests still read MATLAB's files, and only MATLAB's
  load verdicts of `write_mat`'s files (and the case's own manifest check) skip, naming the
  differing files and library versions.
- **Refreshing:** `orun.sh -a <task> -M tests/io/test_matfile.py`, then, with
  `PETAKIT5D_GOLDEN_DIR` set (in a cluster job, e.g. `prun.sh ... 'python
  tests/io/test_matfile.py --refresh'`), `python tests/io/test_matfile.py --refresh
  [--forbid-file <site patterns>]` rewrites the folder from the store in one rename. It refuses a
  store of another oracle commit or a manifest of another key, and refuses to write a file whose
  text still holds a path or a pattern of the `--forbid-file` (a site's own names, kept outside
  the repository). Copy the folder into your worktree, scan it with the gate, and commit it with
  the manifest. `.gitattributes` keeps its files byte for byte on every checkout.

A stored reference is never replaced: a reference changes only with a new oracle tree (a new
`ORACLE_COMMIT`; the orchestrator reruns the packs and reviews what changed) or with a new case
key format (`FORMAT` in `cases.py`, bumped when the meaning of a key or a stored result changes).

## How a case is identified

The **key** is the SHA-256 of what determines MATLAB's result: the key format, the function or
code, `nargout`, the arguments (values by their hash, placeholders by name), the hash of every
input and its name in the work folder, whether files are captured, the device, the
helper folders' contents and, for the harness's own `pkpy_oracle.*` functions, their file. The
Python side, the roles, the comparison and the case id are not part of it. Results are stored by oracle
commit and key; the manifest keeps the key, so CI notices a case or input that changed since its
reference was made, and every entry names its oracle commit, so a reference made with another
commit is flagged (`check_manifests`, and `test_repo_manifests_use_the_current_oracle`).

An input's hash: a `Value` by its value (`vhash`); a `File` or `Tree` by the bytes of its files,
except tiff files and zarr folders (`*.zarr` with their metadata), which count by their
decoded content (`testing.content`: a tiff's data type, pages' shape, voxels and tags without
the layout and writer ones; a zarr array's voxels and its format, shape, chunks, data type,
order, fill value and attributes, not its compressor, filters, separator or chunk bytes), so
that the bytes a library version writes for the same data don't change the key. A tiff or zarr
that does not decode counts by its bytes. A `Data` input (existing data, not written by the
tests) counts by its bytes or sizes as before.

**Keys by content since 2026-11-19.** Before, every file of an input counted by its bytes, so
cpp-tiff 1.8.0 (which places each page's strip after its IFD) changed the keys of every case
with a tiff input. `Case.key(scheme='bytes')` gives that earlier key, and

```
python -m petakit5d.testing.oracle rekey [--dry-run] [--report rows.json] <pytest selection>
```

moves the selected cases' references to their keys by content (with the library versions their
inputs were made with): it copies each result stored under the earlier key, unchanged, to the
new key (every file checked against the original, then one rename; the copy holds
`migrated.json` with its earlier key, and `<commit7>/.rekey/` logs each run), checks that the
copy reads as the original, gives the manifest entries the new key and their tiff descriptors'
tags (read from the store, each checked to be the file the entry describes) and refuses to
change anything else of an entry. Cases whose inputs have no tiff or zarr keep their keys and
results. Run it again on a branch whose manifests were written before; it skips what is done.

## The golden store and concurrency

```
<store>/inputs/<hh>/<hash>.pkv|.file|.tree     inputs, by content hash
<store>/<commit7>/<hh>/<key>/                  one case: meta.json, outputs.pkv, files/, decoded/, stdout.txt
                                               (migrated.json: a result copied from its earlier key)
<store>/<commit7>/.staging/<pack>/<key>/       a result being written (never read)
<store>/<commit7>/.rekey/<run>.json            the results each rekey run copied (old and new keys)
```

Each result is written into the session's own staging folder and published with **one
rename** onto its final name. A rename onto an existing result fails, so of two sessions that
run the same case the first wins and the second drops its copy (`lost_race`); a stopped session
leaves only its staging folder, which nothing reads. Inputs are written to a temporary name and
renamed the same way. Readers look only at published folders (`meta.json` is in every one).

## Value files (`.pkv`)

The exchange format between Python and MATLAB (`write_pkv`/`read_pkv`,
`pkpy_oracle.write_value`/`read_value`): 8 bytes `PKV1\0\0\0\0`; the raw data of every array,
each at an 8-byte aligned offset, column-major, little-endian (char as UTF-16 code units,
logical as one byte, complex as the real block then the imaginary block); a UTF-8 JSON
description; its length as uint64; 8 bytes `PKV1END\0`. JSON nodes:

| kind | node |
|---|---|
| array | `{"k":"a", "c": class, "s": size, "o": offset, "n": bytes, "x": complex}` |
| cell | `{"k":"cell", "s": size, "v": [nodes, column-major]}` |
| struct | `{"k":"struct", "s": size, "f": [fields], "v": [nodes: element by element, field by field]}` |
| string | `{"k":"string", "s": size, "v": [text or null]}` |
| sparse | `{"k":"sparse", "c": class, "s": size, "i": rows, "j": columns (1-based doubles), "v": values}` |
| function handle | `{"k":"func", "t": text}` |
| containers.Map | `{"k":"map", "kt": key type, "vt": value type, "keys": cell, "values": cell}` |
| object | `{"k":"object", "c": class, "v": its value (inputParser: Results) or null, "t": display text}` |
| placeholder | `{"k":"ph", "t": "work" or "path", "n": name, "sub": text}` (arguments only) |
| reference | `{"k":"ref", "p": path of another value file, "h": its hash}` (arguments only) |

Hashes (`vhash`): array `sha256("pk1:a:<class>:<size>:<r|c>:" + raw data)`, size written as
`10,12,8`; cell `sha256("pk1:cell:<size>:" + child hashes joined by ";")`; struct
`sha256("pk1:struct:<size>:<sorted fields>:" + per element the children's hashes in sorted
field order joined by ",", elements joined by ";")` (field order is not part of it; a report
notes it); other kinds similarly (see `vhash`). Manifests keep descriptors: kind, class, size,
hash, and the data of arrays up to 2 KB (base64; char rows as text) and texts up to 4 KB;
elements whose data is kept carry no hash of their own (it is computed again). A cell, struct,
string array or map whose descriptor would take more than 8 KB (compact JSON) keeps only its
kind, size, struct fields or map types, and hash, with its **reading signature** (`"r"`: per
element the kind, the array class, the size of empty arrays and columns, struct fields and map
types, run-length encoded), from which Python results are read exactly as the full value reads
them. CI checks such a value bit for bit by hash and reports kind, size and field differences;
the element-by-element report needs the store. What a hash cannot decide, CI skips with the
reason ("not decided with the manifest alone"), never passes or fails: a tolerance or a custom
comparison against a hash-only value, or a hash-only container without its signature (manifests
written before the signature: regenerate them with `orun.sh -M -D`). A manifest has one line per
case (a changed case is one changed line); older layouts are read too.

## Environment variables

| Variable | Meaning |
|---|---|
| `PETAKIT5D_GOLDEN_DIR` | the golden store (cluster); without it tests compare with the manifests |
| `PETAKIT5D_ORACLE_DIR` | the oracle tree; its commit must equal `ORACLE_COMMIT` |
| `PETAKIT5D_ORACLE_COMMIT` | overrides the oracle commit |
| `PETAKIT5D_MATLAB` | the MATLAB command (default `matlab`) |
| `PETAKIT5D_ORACLE_WORK` | where MATLAB's work folders go (default: the temp folder) |
| `PETAKIT5D_ORACLE_MISSING` | `skip`: cases without a reference are skipped (default: they fail) |
| `PETAKIT5D_ORACLE_REPORT_DIR` | write a JSON report of every compared case there |
| `PETAKIT5D_ORACLE_HARNESS` | the MATLAB side (default `tests/oracle_matlab`) |
| `PETAKIT5D_ORACLE_TEST_STORE` | the harness's own tests make their private stores there (to test on network storage) |
| `PETAKIT5D_FORMATS_SAMPLES` | the folder of the ND2 and CZI sample files (`tests/io/formats_samples.py`); missing files are fetched into it |
| `PETAKIT5D_IO1_CROSS_DIR` | finished binding-matrix folders (`<run>/results.json`), checked besides the golden store's |

The MAT-file tests that need MATLAB (`tests/io/test_matfile.py`: `test_matlab_reads`,
`test_matlab_reads_by_name`, `test_matlab_loads` and `test_matlab_ascii`) read MATLAB's side
from the golden store, so they run wherever `PETAKIT5D_GOLDEN_DIR` is set (the cluster suites),
and skip in GitHub's CI. That side is one oracle case, `matfile.references`: in one MATLAB
session `pkpy_matfile_ref` (`tests/io/matlab_matfile`) saves every case's value with `-v7.3`,
`-v7` and `-v6` and every ASCII case, returns the files' bytes, and loads every file
`write_mat` makes (the case's `Tree` input) with a verdict per file. Its key holds the cases'
expressions and `write_mat`'s bytes, so a new or changed case, or a writer that writes other
bytes, needs a new reference: `orun.sh tests/io/test_matfile.py`, then `orun.sh -M`. The
tests fail on the cluster until it exists. The bytes also follow the libraries behind
`write_mat` (zlib's deflate stream in `-v7`, h5py's and HDF5's file layout in `-v7.3`): a new
h5py, HDF5 or zlib in the lock can give other bytes and needs a new reference too.

The binding matrix (`tests/io/bindings/test_mex_cross.py`: the cpp-tiff and cpp-zarr packages
against the mex PetaKit5D uses, each side writing every case and reading the other's files)
also reads MATLAB's side from the golden store, so it runs in the cluster suites and skips in
GitHub's CI. That side is one oracle case, `io_cross.mex`: `cross_driver.py prepare` makes the
inputs and the packages' files (the case's `Tree` input), and in one MATLAB session
`pkpy_io_cross` (`tests/io/bindings/matlab`) runs `io1_cross_mex` on them and returns its
checks and the files the mex wrote (by reference where they equal a file of the same path
already there: the packages', or the mex's own for its one-thread and `writetiff` files). The
tests put that folder together again, run `cross_driver.py check` on it, and require every
check to pass or to be a known gap that still shows. Its key holds the packages' bytes and the
versions of cpp-tiff, cpp-zarr and numpy (the input's `manifest.json`), so a bump of any of
them, or a package that writes other bytes, needs a new reference: `orun.sh
tests/io/bindings/test_mex_cross.py`, then `orun.sh -M` (about 0.45 GB in the store each; the
tests fail until it exists, naming the versions). The matrix of more than 4 GB
(`cross_driver.py prepare --big`) is not a case; a finished folder of it, prepared and checked
with the installed packages, can be checked with `PETAKIT5D_IO1_CROSS_DIR`.

The ND2 and CZI cases (`tests/io/test_bioformats.py`) run MATLAB's Bio-Formats wrapper on four
public sample files (Bio-Formats' sample images, CC BY 4.0, 84 MB; not in the repository):
`tests/io/formats_samples.py` lists their URLs and SHA-256. `PETAKIT5D_FORMATS_SAMPLES` names
their folder; files missing there are fetched into it (`python tests/io/formats_samples.py
<folder>` fills one by hand), each placed only once its size and SHA-256 are right, a placed
file with other bytes fails, and the tests skip with the reason when the fetch fails offline.
Their references are in the manifest, so they run wherever the variable is set and the
`formats` extra is installed (nd2; on Python 3.12 and newer also czifile and imagecodecs, which the
CZI and the legacy ND2 tests need, so those skip on 3.11, and fail on a newer Python that has nd2
without them); without either they skip, naming which is missing. The cluster verify runs
install the extra and set the variable to a filled folder; GitHub's CI does neither.

The Imaris tests (`tests/tools/test_imaris.py`, `tests/testing/test_ims_content.py`: the
conversions, their oracle cases and the check that a process maps one OpenMP runtime after a
conversion, on Linux) need the `imaris` extra (Parallel_Imaris_Writer) and skip without it,
naming it. GitHub's CI installs it in every test job of the matrix: the pinned Linux job from
`requirements/linux-x86_64-py312-imaris.txt`, a hash-locked file of its own beside the main lock
(made from `requirements/imaris.in` with the `uv pip compile ... --no-deps` line of its header,
since its one dependency, NumPy, is pinned in the main lock) and installed in the same
`--require-hashes` call, the other jobs through `".[test,figures,n5,imaris]"`. The other Imaris
tests use a stand-in for the writer and run everywhere.

Two tests read MATLAB's sources from the oracle tree and skip without it, so they run in the
cluster suites, not in GitHub's CI: the check that the MATLAB identifiers the port copies are in
the MATLAB files the test names (`tests/test_identifier_style.py`; the oracle harness's own
identifier is checked everywhere), and the check that the MATLAB demos' `Save16bit` values are
accepted (`tests/pipeline/test_automatic.py::test_demo_parameter_sets_are_accepted`).

## Troubleshooting

- *no MATLAB reference*: run `orun.sh` for the module, then `orun.sh -M`.
- *the case or its inputs changed since its reference was made*: rerun `orun.sh -M`; if you
  changed nothing, an input generator is not deterministic on this platform, or the manifest
  was written with the earlier keys by bytes (`oracle rekey` on the module, with the pinned
  libraries).
- *reference made with oracle X*: the manifest predates the current oracle tree.
- *MATLAB raised ...; set expect_error=True*: the case calls MATLAB wrongly, or tests an error.
- a size like `MATLAB [10 12 8], Python [8 10 12]`, or a hint that names the mapping: an
  argument or output without its role, or one converted twice (see the hints above). Roles never
  change the key, so fixing them needs no MATLAB run.
- a session that crashes on a case stops the pack; the cases before it are published and the
  log is the pack's `matlab.log`. The next run runs the rest, that case included: select it
  alone (`-k`) to debug it.
- MATLAB's launcher is a shell script: the harness passes nothing but the pack's path on its
  command line (case code goes through `pack.json`).
