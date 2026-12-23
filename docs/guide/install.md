# Installing PetaKit5D-Python

PetaKit5D-Python is installed from PyPI as a wheel, or built from source from a clone of the
repository. Both need Python 3.11 to 3.14 on one of the supported systems
([platforms.md](../platforms.md)). Python 3.15 needs h5py wheels for it, which don't exist yet
(cpp-tiff and cpp-zarr have them since 1.9.0), so PetaKit5D-Python does not install there.

## From PyPI

In a fresh virtual environment:

```
python -m venv /opt/envs/petakit5d
source /opt/envs/petakit5d/bin/activate        # Windows: \opt\envs\petakit5d\Scripts\activate
pip install petakit5d
```

The wheels need no compiler:

| System | Wheel | Python |
|---|---|---|
| Linux x86-64, glibc 2.28 or newer | `manylinux_2_28_x86_64` | CPython 3.11; CPython 3.12 to 3.14 (one stable-ABI wheel, `cp312-abi3`, which serves later versions once cpp-tiff and cpp-zarr have wheels for them) |
| macOS on Apple silicon, 13 or newer | `macosx_13_0_arm64` | the same |
| Windows x86-64 | `win_amd64` | the same |

Free-threaded Pythons (`3.14t`) get no wheel; the port is not tested on them. The project
publishes no source distribution, so where no wheel fits pip finds no `petakit5d` to install; a
source build ([below](#from-source)) needs the same systems, for the cpp-tiff and cpp-zarr wheels
([platforms.md](../platforms.md)). The Linux wheels need pip 20.3 or newer, which knows their
`manylinux_2_28` tag: Python 3.11 and newer come with one, but an older pip in the environment
finds no wheel of `petakit5d` (and installs old versions of cpp-tiff and cpp-zarr when asked for
them alone), so update it first: `python -m pip install --upgrade pip`.

While only the release candidates of 1.0.0 are out, `pip install petakit5d` takes the newest
candidate in a fresh environment (over an older one, add `-U`); `pip install "petakit5d>=1.0.0rc4"`
asks for this one or a newer version, also where an older one is installed. Leave out `--pre`: it
lets pip take pre-releases of every package it installs, the dependencies too, such as NumPy's and
SciPy's candidates, which the package's releases are not tested with.

The [optional extras](#optional-extras) go in brackets after the name, quoted so that the shell
does not expand them: `pip install "petakit5d[figures,n5]"`.

## From source

A source build takes about a minute to build the C++ modules, and needs Python's headers (on Linux
distributions the `python3-dev` or `python3-devel` package) and a C/C++17 compiler with OpenMP:

| System | Compiler | Before `pip install` |
|---|---|---|
| Linux x86-64 | GCC 9 or newer (or Clang with libomp) | nothing |
| macOS (Apple silicon) | Apple Clang (Xcode command line tools) | `brew install libomp` |
| Windows x86-64 | MinGW-builds' GCC 12.2.0 with the UCRT (`bash tools/get_mingw.sh` fetches it), else MSVC from Visual Studio 2022 ("Desktop development with C++"): [platforms](../platforms.md), "Windows: the toolchain of a source build" | nothing |

From a clone of the repository, in a fresh virtual environment as above:

```
pip install .
```

The extras are then `pip install ".[figures,n5]"` and so on.

## Checking the install

Either way, pip installs NumPy, SciPy, scikit-image, h5py, cpp-tiff and cpp-zarr, and the two
commands `pk5d` and `pk5d-master` ([cli.md](../cli.md)). Check the install with

```
pk5d list                     # the ported functions, by Python and MATLAB name
python -c "import petakit5d; print(petakit5d.__version__)"
```

On Linux the C++ modules share the OpenMP runtime of the cpp-zarr wheel, so a process has one
pool of threads ([decisions/0008](../decisions/0008-openmp-runtime.md)). The build flags and the
toolchains of each system are in [platforms.md](../platforms.md) and
[decisions/0001](../decisions/0001-build.md).

On macOS the package needs the cpp-zarr and cpp-tiff releases it requires (1.8 and newer): their
1.7.3 wheels crash when both are used in one process (the second one imported, on its first
write), and `pip install` replaces them ([platforms.md](../platforms.md), "macOS: cpp-tiff and
cpp-zarr 1.7.3 and 1.8").

## Windows: long paths

Windows limits a path to 260 characters, the terminating null included, unless long paths are
enabled for the machine, and they are off by default. Past the limit the package's file code
(folders, MATLAB-format files, copies) and cpp-tiff's writer fail: `FileNotFoundError`
(`[WinError 206] The filename or extension is too long`, or `[Errno 2] No such file or
directory`) or cpp-tiff's `RuntimeError: Failed to write "..."`.

- **MATLAB-style names in deep folders reach the limit.** A raw file's name such as
  `Scan_Iter_0000_0000_CamA_ch0_CAM1_stack0000_488nm_0000000msec_0000000000msecAbs_000x_000y_000z_0000t.tif`
  has 104 characters, and its results get longer names in subfolders of the data folder
  (`matlab_decon/decon_info/`, `MIPs/`, ...): a data folder of 100 to 150 characters is enough to
  reach the limit. (The package writes paths with `/` on Windows too; either separator works in
  the paths you give it: [platforms](../platforms.md), "Path separators".)
- **Results need 5 characters more.** The package writes each result under a temporary name in
  its folder and renames it when it is complete (`<name>_<uuid>`, with 4 characters of the uuid
  on Windows, as MATLAB has it). So without long paths a result's final path must stay below 255
  characters, not 260: one of 255 already fails at its temporary name. A zarr array's folder
  needs more room still, below about 205 characters (195 for a large file's): its `.zarray` is
  written under a name 32 characters longer first. An Imaris file's longest temporary name is 22
  characters longer than its final one: `<name>_<uuid>_<8 hex>.ims.partial` (the uuid's 4,
  Parallel_Imaris_Writer's 8 hex digits, two underscores and `.partial`). A zarr result has a
  temporary name 9 characters longer than a tiff's (`<name>_<uuid>.zarr_<8 hex>`; a large file's,
  made in blocks, `<name>.zarr_<uuid>_<8 hex>`, 18 while it is made).

Enabling long paths removes the limit, for results and temporary names alike. Enable them once
per machine, as an administrator, in PowerShell (the second command shows the setting, `0x1`
when on):

```
New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" `
    -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force
reg query HKLM\SYSTEM\CurrentControlSet\Control\FileSystem /v LongPathsEnabled
```

or with the group policy "Enable Win32 long paths" (Computer Configuration > Administrative
Templates > System > Filesystem), or the "Disable path length limit" button at the end of the
python.org installer. Python is long-path aware, so the package and the libraries it calls take
longer paths in Python processes started afterwards (a restart makes sure every program sees the
setting). GitHub's Windows runners have long paths on, and the test suite passes there with paths
of more than 300 characters.

## Optional extras

Each extra adds the dependencies of a group of functions. Without it the rest of the package
works, and a function that needs the extra says which one to install. The table gives the
commands for PyPI; from a clone write `".[figures]"` for `"petakit5d[figures]"`.

| Extra | Install | For | Licenses |
|---|---|---|---|
| `figures` | `pip install "petakit5d[figures]"` | the figures of the decon wrappers (back projector and OTF masks), the MIP masks, the PSF and FSC plots, tile positions (`petakit5d.tools.figures`): matplotlib | matplotlib (PSF-based, permissive) |
| `n5` | `pip install "petakit5d[n5]"` | N5 with blosc, MATLAB's N5 compression, and zstd before Python 3.14 (`petakit5d.io.n5`): numcodecs | MIT |
| `formats` | `pip install "petakit5d[formats]"` | ND2 and CZI files (`petakit5d.io.bioformats`): nd2, and on Python 3.12 or newer czifile and imagecodecs (Python 3.11: ND2 only, see below). Bio-Formats itself is not ported | BSD-3 (their dependencies BSD-3 or MIT, typing-extensions PSF-2.0, packaging Apache-2.0 or BSD-2) |
| `imaris` | `pip install "petakit5d[imaris]"` | the Imaris conversion (`petakit5d.tools.imaris_conversion_dataset`, [imaris.md](imaris.md)): Parallel_Imaris_Writer 1.4.0 or newer | Apache-2.0 |
| `basic` | `pip install "petakit5d[basic]"`, then `pip install --no-deps basicpy==2.0.0` | the phase-image flat field (`petakit5d.flatfield.basic`): BaSiCPy and PyTorch | MIT, BSD |
| `gpu` | `pip install "petakit5d[gpu]"` | the GPU paths (deconvolution with its OTFs and back projectors, and SIM reconstruction on the GPU): CuPy, CUDA 12.9's runtime and NVRTC, cuFFT 11.0.8, and on Linux x86-64 nvCOMP through the `gpu` extras of cpp-tiff and cpp-zarr ([GPU](#gpu) below) | CuPy MIT; cuda-pathfinder and, with CuPy 14.3.0, cuda-bindings, cuda-core and nvmath-python Apache-2.0; NVIDIA's licenses for the CUDA libraries and nvCOMP |
| `test` | in a clone: `pip install ".[test]"` | pytest, to run the test suite (the tests are in the repository, not in the wheels) | MIT |
| `dev` | in a clone: `pip install ".[dev]"` | pytest and ruff, for development | MIT |

Extras combine: `pip install "petakit5d[figures,n5,formats]"`.

**ND2 and CZI files on Python 3.11:** the czifile releases that read the CZI files, and the
imagecodecs release they need, require Python 3.12, so on Python 3.11 the `formats` extra installs
nd2 alone, and a `.czi` file raises an error that says so. ND2 files are read there, but for those
in the old (legacy) format, whose JPEG 2000 frames nd2 decodes with imagecodecs: for them add it,
`pip install "petakit5d[formats]" imagecodecs` (2026.3.6 is its last release for Python 3.11). On
Python 3.12 and newer the extra has everything.

Results that 1.0.0rc3 or earlier converted from files with another number of channels than 2:
[index.md](index.md#files-converted-from-nd2-and-czi-before).

**BaSiCPy:** BaSiCPy 2.0.0 declares `scipy<1.13`, which this package's `scipy>=1.13` rules out,
although it uses only `scipy.fft`. The `basic` extra therefore installs its dependencies, and
BaSiCPy goes in after them with `--no-deps`. The phase flat field matches MATLAB's BaSiC to about
a percent, not bit for bit (`parity/flatfield.md`).

## GPU

A GPU is optional: every CPU path imports and runs without CuPy and without a GPU. The GPU paths
(deconvolution with its OTFs and back projectors, and SIM reconstruction on the GPU) need an
NVIDIA GPU, a driver for CUDA 12 and the `gpu` extra's packages, all from PyPI (no CUDA toolkit
is needed):

```
pip install "petakit5d[gpu]>=1.0.0rc4"   # this candidate or newer
```

(Without `--pre`, which would also take pre-releases of CuPy and the CUDA packages; from a clone
the extra is `".[gpu]"`.)

The extra pins cuFFT to 11.0.8.103 and keeps CuPy, CUDA's runtime and NVRTC and cuda-pathfinder
within the releases the GPU results were measured with (CuPy 14, CUDA 12.9). The measured
versions themselves:

```
pip install cupy-cuda12x==14.2.0 nvidia-cuda-runtime-cu12==12.9.79 \
    nvidia-cuda-nvrtc-cu12==12.9.86 nvidia-cufft-cu12==11.0.8.103 cuda-pathfinder==1.8.6
```

cuFFT 11.0.8 is the version MATLAB R2024b bundles: with it the GPU FFTs give MATLAB's bits.
CUDA 12.9's NVRTC compiles for every GPU from Volta to Blackwell. The reasons and measurements
are in [decisions/0003](../decisions/0003-gpu.md); `python -m petakit5d.gpu.selftest` checks a
GPU environment.

On Linux the GPU deconvolution also reads its tiff and zarr files straight into GPU memory and
writes its results from it, with cpp-tiff's and cpp-zarr's GPU paths ([gpu_io.md](gpu_io.md)).
For compressed data these need NVIDIA's nvCOMP, which the `gpu` extra installs on Linux x86-64
through the `gpu` extras of cpp-tiff and cpp-zarr (`nvidia-libnvcomp-cu12>=5,<7`; the GPU tests
ran with 6.1.0.15; NVIDIA's license, as the CUDA libraries). Without it such files are read and
written on the CPU, with the same results.

## The CPU FFT backends

The CPU FFTs run MATLAB's FFT driver on one of two backends:

- **`permissive`, the default and the supported one:** pocketfft (BSD-3), built in. Results
  differ from MATLAB's in the last bits, within the approved tolerances: single-precision
  transforms by up to about 5e-7 relative, deconvolved uint16 volumes by 1 count in a few
  thousandths of a percent of the voxels. The tolerances are record 0006
  ([decisions/0006](../decisions/0006-fft-backends.md)); the exceptions that follow from them are
  listed in [parity/index.md](../parity/index.md). One of them: many OMW iterations on data where
  they don't settle, such as the widefield demo's 20, amplify the last bits in a few bright spots,
  as they amplify the difference between MATLAB's own CPU and GPU results
  ([parity/decon.md](../parity/decon.md)).
- **`exact`:** a loader for FFTW 3.3.8 built as MATLAB builds it (records 0002 and 0006), two
  shared libraries that the project doesn't build or ship. With such libraries the FFTs, and so
  deconvolution, registration, spectra and FSC, give MATLAB's bits on Linux x86-64.

To use FFTW libraries built elsewhere, point `PETAKIT5D_FFTW` at them and choose the backend.
The variable names a folder with the single and double precision libraries (`libpk5d_fftw3f.so`
and `libpk5d_fftw3.so` on Linux, `libpk5d_fftw3f.dylib` and `libpk5d_fftw3.dylib` on macOS,
`pk5d_fftw3f.dll` and `pk5d_fftw3.dll` on Windows), or the two paths separated by `os.pathsep`:

```
export PETAKIT5D_FFTW=/opt/fftw-matlab/lib   # a placeholder: where the two libraries are
export PETAKIT5D_FFT=exact                   # or auto: exact when the libraries are there
```

`petakit5d.fft.set_backend("exact")` chooses it in a running process, and functions that take
FFTs accept `backend="exact"` per call. The loader doesn't check which FFTW it was given: for
MATLAB's bits, `petakit5d.fft.info("exact")` must report `fftw-3.3.8-sse2-avx` for both
libraries (another build or version, such as a distribution's FFTW, gives other last bits).

**License note.** FFTW is GPL-2.0-or-later. PetaKit5D-Python is BSD-3-Clause and its own code
contains no GPL code (its Linux and Windows wheels carry GCC's runtime libraries, under the GPL with
the GCC Runtime Library Exception: `THIRD_PARTY_NOTICES.md`), and the project puts no FFTW in its
repository or on PyPI. Using such libraries on your own machines
puts no obligation on you; a program or environment that you distribute together with them is
covered by the GPL. The GPU path uses NVIDIA's cuFFT, which is not GPL.

## Development installs

For work on the package, build the C++ modules in a build tree outside the clone, so that the
clone holds only sources, and point the package at it; the steps are in the package's
`README.md` ("Development").
