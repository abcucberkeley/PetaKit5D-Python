# PetaKit5D-Python

PetaKit5D-Python is the newer, faster successor of MATLAB PetaKit5D, in Python: petabyte-scale 5D
image processing for light-sheet microscopy (deskew and rotation, deconvolution, stitching,
conversions and tools, the microscope pipeline, point detection and tracking, SIM reconstruction
and the cluster job framework), with the same results and the same files on disk as
MATLAB PetaKit5D, and no MATLAB or MATLAB Runtime. The hot paths are C++ and CUDA kernels behind
Python bindings. Where results differ from MATLAB's, the differences are listed in
`docs/parity/index.md`.

Status: a release candidate of the first release, 1.0.0 (on PyPI as a pre-release). This
repository holds the port. The MATLAB PetaKit5D repository stays the reference: the port's
oracle tests compare its results with MATLAB's, made from checkouts of that repository at the
commit `tests/oracle_matlab/ORACLE_COMMIT` names (`docs/testing.md`).

PetaKit5D-Python replaces PyPetaKit5D, the Python wrapper of the compiled MATLAB package (PyPI
`pypetakit5d`), and the compiled package itself: `pk5d mcc-shim` lets PetaKit5D-GUI and
PyPetaKit5D run the port in place of the MATLAB Runtime, and `pk5d-master` takes the compiled
master's calls (`docs/migration.md`, "PetaKit5D-GUI and PyPetaKit5D: the switch"). The
deconvolution's defaults are the port's own (OMW with 2 iterations, on a padded FFT domain);
`docs/migration.md` says how to get MATLAB's. The user guide starts at `docs/guide/index.md`.

## Speed

Measured on 2026-12-27 and 28 with the package code of `a974ea2`, against MATLAB R2024b running
MATLAB PetaKit5D at `0114e4a` and the compiled package of its release v1.4.6. CPU only, on nodes
with two Intel Xeon Gold 6146 (24 cores), data on network storage. Each comparison ran on three
nodes or sets of nodes, interleaved, after a warm-up run that doesn't count; the ranges are those
of the three places. Later commits up to 1.0.0 are fixes and were not timed. No workflow or whole
demo was slower than MATLAB; two single tiff steps in the demos were, because MATLAB's demo had just
read the same file (read alike, they are not slower). The method and the full tables are in
`docs/benchmarks_e2e.md`.

**One task as its own process,** as a cluster job runs it (the deskew and rotation of one demo
tile of 500 frames, tiff in and out; 24 CPUs):

| | whole task | of it start-up + teardown |
|---|---|---|
| PetaKit5D-Python (`python -m petakit5d.jobs.exec`) | 0.88-0.94 s | 0.15-0.21 s |
| MATLAB job (`matlab -batch`) | 7.6-7.7 s | 6.6-6.7 s |
| compiled MATLAB job (`run_mccMaster.sh`) | 5.6 s | 4.5-4.6 s |

**Cluster mode** (the job framework on Slurm: a master job with 8 CPUs, one task per worker job
with 1 CPU; wall time):

| workflow | PetaKit5D-Python | MATLAB jobs | compiled MATLAB jobs |
|---|---|---|---|
| the generic computing framework demo (16 tasks) | 14.8-15.8 s | 28.2-34.2 s | 31.0-37.2 s |
| the demo dataset's deskew and rotation (16 tiles, zarr results) | 12.0-14.5 s | 25.6-28.7 s | 31.5-31.7 s |
| a large-file deskew and rotation (generated data, two channels of 10,700 x 1,481 x 763) | 31.1-34.8 s | 84.0-86.4 s | not measured |

For the small tasks most of the difference is the start-up of each job: about 0.07 s for
PetaKit5D-Python and 9 s for MATLAB.

**The paper's demos in one process** (local mode, 24 CPUs; without the steps that only MATLAB
has):

| demo | PetaKit5D-Python | MATLAB | ratio |
|---|---|---|---|
| eight of the nine paper demos, in total (without the fast tiff and zarr readers and writers) | 821.2-852.8 s | 1,859.2-1,942.1 s | 0.44 |
| RL deconvolution | 338.9-398.0 s | 955.4-1,070.8 s | 0.34-0.37 |
| useful tools | 197.4-214.4 s | 314.7-330.6 s | 0.62-0.68 |
| large-scale processing | 121.4-139.6 s | 327.1-336.4 s | 0.37-0.41 |
| the same with `fft_padding='none'` | 119.1-146.2 s | (as above) | 0.36-0.43 |
| zarr stitching | 51.8-57.8 s | 70.6-87.0 s | 0.66-0.73 |
| phase and 2-photon stitching | 30.6-32.2 s | 42.1-46.1 s | 0.70-0.73 |
| widefield and confocal deconvolution | 14.8-16.2 s | 72.3-77.1 s | 0.20-0.22 |
| the same with `fft_padding='none'` | 23.6-25.6 s | (as above) | 0.33-0.35 |
| geometric transformation | 24.2-26.4 s | 27.2-31.1 s | 0.85-0.94 |
| generic computing framework | 10.9-12.8 s | 12.8-14.0 s | 0.84-0.95 (no difference) |
| fast tiff and zarr readers and writers | 17.2-19.3 s | 16.4-17.5 s | 1.03-1.11 (no difference) |
| microscope pipeline, single dataset | 34.5-39.9 s | 54.8-58.7 s | 0.63-0.68 |
| microscope pipeline, single dataset, no stitching | 11.8-13.1 s | 16.5-18.1 s | 0.68-0.72 |

"No difference" means that the ratio is within the spread of repeated runs in at least two of the
three places. By default the port pads the data of the large-scale and the widefield and confocal
demos' deconvolutions to sizes with fast FFTs, which changes the result; `fft_padding='none'` keeps
MATLAB's sizes (timed in a later run).

## Install

From PyPI, as wheels (no compiler needed):

```
pip install petakit5d
```

It runs on Python 3.11 to 3.14: there are wheels for CPython 3.11 and for 3.12 and newer (one
stable-ABI wheel) on Linux x86-64 (glibc 2.28 or newer), macOS on Apple silicon (13 or newer) and
Windows x86-64. Python 3.15 needs h5py wheels for it, which don't exist yet, so PetaKit5D-Python
does not install there. While only the release candidates of 1.0.0 are out, `pip install petakit5d`
takes the newest candidate in a fresh environment (over an older one, add `-U`);
`pip install "petakit5d>=1.0.0rc5"` asks for this one or a newer version. Leave out `--pre`: it
also takes pre-releases of the dependencies, NumPy's and SciPy's among them. The optional extras
go in brackets, quoted for the shell: `pip install "petakit5d[figures,n5,imaris]"`. The extras, the
GPU packages and the FFT backends are in `docs/guide/install.md`, the supported systems in
`docs/platforms.md`.

From source, from a clone of this repository, on the same systems (the cpp-tiff and cpp-zarr
wheels it needs exist for those only). It needs Python 3.11 to 3.14 with its headers (on Linux
distributions the `python3-dev` or `python3-devel` package) and a C/C++17 compiler with OpenMP:

| System | Compiler | Before `pip install .` |
|---|---|---|
| Linux | GCC 9 or newer (or Clang with libomp) | nothing |
| macOS (Apple silicon) | Apple Clang (Xcode command line tools) | `brew install libomp` |
| Windows | MinGW-builds' GCC 12.2.0 with the UCRT (`bash tools/get_mingw.sh` fetches it), else MSVC from Visual Studio 2022 ("Desktop development with C++"): `docs/platforms.md` | nothing |

```
pip install .                   # or: pip install ".[test]" for the test tools
```

The build uses scikit-build-core, CMake and nanobind; pip fetches them. A GPU is optional:
the package imports and runs every CPU path without CuPy and without a GPU. The extras and the
GPU packages are in `docs/guide/install.md`; from a clone the extras are `".[gpu]"` and so on.

On Linux the modules share the OpenMP runtime of the cpp-zarr and cpp-tiff wheels, so that a
process has one pool of threads: the build links the libgomp that the cpp-zarr wheel bundles
(pip fetches cpp-zarr for the build; with `--no-build-isolation` or CMake directly, install it
first) and puts a copy next to the modules. `-DPK5D_OPENMP_SHARE=OFF` (with pip:
`-Ccmake.define.PK5D_OPENMP_SHARE=OFF`) links the toolchain's instead
(`docs/decisions/0008-openmp-runtime.md`).

### CPU FFTs

The CPU FFTs (`petakit5d.matlabcompat.fft`, `petakit5d.fft`) run MATLAB's FFT driver on one of
two backends:

- `permissive`, the default and the supported one: pocketfft (BSD-3), built in. Results differ
  from MATLAB's in the last bits (single precision: relative differences up to about 5e-7),
  within the approved tolerances; the measurements and tolerances are in
  `docs/decisions/0006-fft-backends.md`.
- `exact`: a loader for FFTW 3.3.8 built as MATLAB builds it, two shared libraries
  (GPL-2.0-or-later) that this project doesn't build or ship. With such libraries, built
  elsewhere as the decision records describe, the FFTs give MATLAB's bits on Linux x86-64: point
  `PETAKIT5D_FFTW` at them (a folder, or the two paths), then choose the backend with
  `PETAKIT5D_FFT=exact` (or `auto`: exact when the libraries are there) or
  `petakit5d.fft.set_backend("exact")`. Every call may also name its backend
  (`backend="exact"`), so both can be used in one process.

On Windows, MSVC compiles pocketfft without its vector code: the results are the same, the FFTs
take 1.2 to 1.3 times as long (`docs/decisions/0006-fft-backends.md`). clang-cl (Visual Studio's
"C++ Clang tools for Windows") compiles the vector code; the build has not been tried with it yet.

## Development

From the repository's root, build the extension modules in a build tree outside the clone and
point the package at it:

```
pip install -r requirements/linux-x86_64-py312.txt   # Linux, Python 3.12; the build tools, pytest, ruff
cmake -S . -B ../pk5d-build -G Ninja
cmake --build ../pk5d-build
export PYTHONPATH=$PWD/src PETAKIT5D_EXT_DIR=$PWD/../pk5d-build/petakit5d/_ext
python -m pytest tests
```

`cmake --build` is incremental, and picks up new kernel folders by itself. Lint and format
with `ruff check .` and `ruff format .`.

### Layout

```
src/petakit5d/   the package: core, params, matlab, matlabcompat, io, fft, kernels, gpu,
                 jobs, tools, flatfield, deskew_rotate, decon, stitch, pipeline, detection,
                 sim, cli, testing
cpp/             C++ kernels, one folder per kernel group; common/ shared headers;
                 cuda/ GPU kernel sources (compiled at run time)
tests/           pytest, one folder per area
docs/            conventions, decisions, parity exceptions, mapping to the MATLAB names
requirements/    pinned environments (*.in are the inputs of the lock files)
```

### Kernel groups

Each folder `cpp/<group>/` with a `CMakeLists.txt` becomes the module `petakit5d._ext.<group>`:

```cmake
pk5d_add_extension(<group> <sources>...
                   [AVX2] [AVX2_SOURCES <sources>...] [NO_OPENMP]
                   [LIBRARIES <libs>...] [INCLUDE_DIRS <dirs>...] [DEFINITIONS <defs>...])
```

Every kernel is built with `-O3`, OpenMP and `-ffp-contract=off` (MSVC: `/O2 /fp:precise`),
never with `-march=native` or fast-math, so that results don't depend on the machine;
`AVX2` adds `-mavx2` on x86-64 only. Kernels take `(y, x, z)` Fortran-ordered arrays, release
the interpreter lock and take their thread count as an argument. See
`docs/decisions/0001-build.md`.

### Tests

Markers: `gpu` (skipped without a usable GPU), `cluster` (skipped unless
`PETAKIT5D_TEST_SLURM_CONFIG` is set), `demodata` (skipped unless `PETAKIT5D_DEMO_DATA` has the
test's dataset), `slow`, `oracle`. Site-specific values come only from environment variables:
`PETAKIT5D_ORACLE_DIR`, `PETAKIT5D_GOLDEN_DIR`, `PETAKIT5D_DEMO_DATA`,
`PETAKIT5D_TEST_SLURM_CONFIG`, `PETAKIT5D_TEST_SLURM_SCRATCH`, `PETAKIT5D_TEST_FFTW`.

## Citation

PetaKit5D-Python is the Python successor of MATLAB PetaKit5D. Please cite the PetaKit5D paper if you
find the software useful for your research:

`Ruan, X., Mueller, M., Liu, G., Görlitz, F., Fu, T., Milkie, D.E., Lillvis, J.L., Kuhn, A., Chong, J.G., Hong, J.L., Herr, C.Y.A., Hercule, W., Nienhaus, M., Killilea, A.N., Betzig, E. and Upadhyayula, S. Image processing tools for petabyte-scale light sheet microscopy data. Nature Methods 21, 2342–2352 (2024). https://doi.org/10.1038/s41592-024-02475-4`

## License

BSD 3-Clause from the first release on; see `LICENSE`. (The history's first commits, of
2026-11-11, carried a copy of the MATLAB PetaKit5D repository's license file until it was replaced the same
day; no release was made under it.) The notices of the third-party work the package derives from or
bundles are in `THIRD_PARTY_NOTICES.md` (included with the package).

The CPU FFTs use pocketfft (BSD 3-Clause, `cpp/fft/third_party/pocketfft/LICENSE.md`, included
with the package). PetaKit5D-Python's own code contains no GPL code. The Linux and Windows wheels
carry GCC's runtime libraries (libgomp on both, libgcc_s_seh-1 on Windows; libstdc++ and libgcc
linked statically), which are under the GPL with the GCC Runtime Library Exception, as in the
cpp-tiff and cpp-zarr wheels; `THIRD_PARTY_NOTICES.md` lists every bundled component. FFTW, which
gives MATLAB's exact FFT bits, is GPL-2.0-or-later; the project doesn't ship it, and the `exact`
backend only loads FFTW libraries that are built elsewhere. A program that is distributed together
with such libraries is covered by the GPL. The GPU path uses NVIDIA's cuFFT, which is not GPL.
