# Releasing PetaKit5D-Python

The plan for the first release and the checklist for every release: the version, the
wheels, the licenses of everything the wheels bundle or require, the release notes, and how the
package moved into this repository. What waits for a decision of the user is marked **(user)**.

## Version and metadata

- **Scheme:** PEP 440. The first release is `1.0.0` (the user, 2026-12-03), after the release
  candidates `1.0.0rc1`, `1.0.0rc2`, ...; between releases the version is the next one's `.dev0`.
  The version lives in `src/petakit5d/_version.py` alone (`pyproject.toml`
  reads it), so a release changes that one line.
- **Metadata** (`pyproject.toml`): license `BSD-3-Clause` with `LICENSE`,
  `THIRD_PARTY_NOTICES.md` and pocketfft's license in the wheel's `licenses/`; Python 3.11 and
  newer; the classifiers of the tested platforms and Pythons; `[project.urls]`: the repository
  (home page and source), its `docs/` on `main`, its issues and its releases (the changelog).
- **Dependencies:** NumPy, SciPy, scikit-image, h5py, cpp-zarr and cpp-tiff. The floors are
  cpp-zarr 1.9.0 and cpp-tiff 1.9.0 since 2026-12-09, together (`>=1.9.0,<2`), in both
  `[project] dependencies` and `[build-system] requires` (the Linux build links cpp-zarr's OpenMP
  runtime, below): both come from a new image and bundle a new libgomp file, so a 1.9.0 of one
  beside an earlier release of the other would load two OpenMP runtimes; both raise `GpuError` (a
  `RuntimeError`) with `work_may_still_run` for failures of their GPU paths, which `gpu/` uses
  where it exists; cpp-zarr's GPU path works without nvCOMP (the data take the CPU route inside
  it); and they keep what the earlier floors were for (cpp-zarr 1.8.2's Windows file handling,
  whole-or-nothing `.zarray` write and one zlib, zlib-ng 2.0.7, 1.8.3's errors for an all-zero
  chunk or a `.zarray` that can't be removed, 1.8.4's error that names a chunk file that can't
  be read and its fix of the crash after a failed allocation; cpp-tiff 1.8.1's zstd 1.6.0
  security release, 1.8.2's fix of forked children that hung at their first call of more than
  one thread, and its GPU API, reads into GPU memory and writes from it, `gpu_available()`).
  Since 1.0.0rc2 the GPU deconvolution uses both libraries' GPU reads and writes, cpp-zarr's
  (`gpu/zarr.py`) as well as cpp-tiff's ([decisions/0013](decisions/0013-gpu-io.md)); nvCOMP,
  which they need for compressed data, comes with the `gpu` extra on Linux x86-64 ("The GPU
  extra", below). The lock file has cpp-tiff 1.9.1 since 2026-12-10, beside cpp-zarr 1.9.0: a
  release of fixes with 1.9.0's libgomp and Python API, none of which the port needs, so the
  floor stays 1.9.0 (checklist item 1).
- **SciPy 2.0:** `scipy>=1.13` has no upper bound, so on Python 3.12 and newer pip takes 2.0 once
  it is out (2.0 does not support 3.11). On 2.0.0rc1 with NumPy 2.6.0rc1 (2026-12-22, Linux,
  Python 3.12, no GPU) the suite passed but for 25 tests: 24 that turn the `DeprecationWarning` of
  `read_mat` into an error, and the one that asks for a release in `lsq.SCIPY_CHECKED`; until 2.0
  is added there, small shift assignments run on SciPy's own objects, with the same results,
  slower. SciPy 2.0 deprecates its sparse matrix classes (`csr_matrix` and its kin; removed in 2.2
  at the earliest). The package uses the sparse arrays, but for `read_mat`, whose documented type
  for a sparse variable is `csc_matrix`: reading one gives a `DeprecationWarning` there, which
  Python hides by default.

## Wheels

### The matrix

| Platform | Wheel tag | Build | Repair | OpenMP runtime |
|---|---|---|---|---|
| Linux x86-64 | `manylinux_2_28_x86_64` (auditwheel also tags it `manylinux_2_24`) | GCC 14 of the image `quay.io/pypa/manylinux_2_28_x86_64` 2026.10.26-1, pinned by its digest (`sha256:e0adf185...2188a3`), the image of the cpp-zarr and cpp-tiff 1.9.0 wheels | auditwheel | the cpp-zarr wheel's libgomp, carried in the wheel (below) |
| macOS arm64 | `macosx_13_0_arm64` | Apple Clang | delocate | LLVM's libomp, built for macOS 13.0 from LLVM's sources and copied in by delocate |
| Windows x86-64 (the user's choice of 2026-11-21: [decisions/0011](decisions/0011-windows-toolchain.md)) | `win_amd64` | MinGW-builds' GCC 12.2.0 (UCRT), the toolchain of the cpp-zarr and cpp-tiff wheels (`tools/get_mingw.sh`), the Ninja generator (`PETAKIT5D_WINDOWS_TOOLCHAIN=mingw`) | delvewheel `--no-diagnostic` (nothing to copy in) | the toolchain's `libgomp-1.dll`, with `libwinpthread-1.dll` and `libgcc_s_seh-1.dll`, which the build puts next to the modules under their own names: one runtime with cpp-zarr and cpp-tiff |
| Windows x86-64, MSVC: built, tested and checked, not released (the check of a source build with Visual Studio) | `win_amd64` | MSVC (on the windows-2025 runners Visual Studio 2026's, toolset 14.51), `/openmp:llvm` | delvewheel `--no-diagnostic` | `libomp140.x86_64.dll`, which delvewheel copies in with the C++ runtime |

For each platform two wheels: **CPython 3.11** (`cp311-cp311`) and **CPython 3.12 and newer**
(`cp312-abi3`), with nanobind's stable ABI. The modules use no Python API outside the limited API
(a capsule is the only direct call), so one abi3 wheel serves 3.12, 3.13, 3.14 and later
versions (Python 3.15 once h5py has wheels for it, the last required package without them since cpp-tiff
and cpp-zarr 1.9.0; until then PetaKit5D-Python does not install there). Free-threaded Pythons (`cp314t`) get no wheel: they have no stable ABI.
`[tool.cibuildwheel]` in `pyproject.toml` holds the matrix; `cibuildwheel` builds it on each
platform (the workflow below), or, on Linux machines with Apptainer only, the same recipe that
builds the cpp-zarr and cpp-tiff wheels (a script that runs cibuildwheel's steps in the same
image).

Each wheel is tested where it is built, in a fresh environment, by cibuildwheel's test command:
the smoke tests and the OpenMP runtime tests (`tests/test_smoke.py`,
`tests/test_openmp_runtime.py`); the abi3 wheel also on CPython 3.14 (the `cp314-*` entry of the
matrix, for which cibuildwheel tests the abi3 wheel instead of building one). The full suite runs
against an installed wheel in CI (below).

### The OpenMP runtime

- **Linux:** the modules link the libgomp that the cpp-zarr wheel bundles
  (`libgomp-6a29c32d.so.1.0.0` since cpp-zarr 1.9.0, the image's libgomp renamed by auditwheel) and carry a copy in
  `petakit5d/_ext/` with the RUNPATH `$ORIGIN`, so that a process has one OpenMP runtime with
  cpp-zarr and cpp-tiff ([decisions/0008](decisions/0008-openmp-runtime.md)). auditwheel leaves
  the copy in place and bundles nothing else: the modules need only the C library, libm,
  libpthread, libdl and the loader (libstdc++ and libgcc are linked statically and hidden). The
  name depends on the image, so the image is pinned in all three projects and changes in all three
  together. With it the build puts GCC's `COPYING3` and `COPYING.RUNTIME` (the repository's
  `licenses/gcc/`, whose SHA-256 it checks) into `petakit5d/_ext/licenses/gcc/`
  (THIRD_PARTY_NOTICES.md).
- **macOS:** LLVM's libomp (21.1.8), built by `tools/build_libomp.sh` (cibuildwheel's
  before-all) from LLVM's release sources, fetched by URL and SHA-256, for the wheel's deployment
  target, macOS 13.0, the target of the cpp-zarr and cpp-tiff wheels; delocate copies it into
  `petakit5d/.dylibs/`. Homebrew's libomp would not do: a bottle is built for the machine's macOS
  (15.0 on the macOS 15 runners, and Homebrew has none for macOS 13 or 14), so the wheel's target
  would follow it, and a `macosx_15_0` wheel installs on no older macOS, though every dependency
  supports macOS 13. The script also copies the sources' `openmp/LICENSE.TXT` and the license of
  Intel's ittnotify code that libomp compiles in (`runtime/src/thirdparty/ittnotify/LICENSE.txt`)
  into the install folder, from where the build puts them into
  `petakit5d/_ext/licenses/llvm-openmp/`, checking their SHA-256 (THIRD_PARTY_NOTICES.md).
- **Windows (the release's wheels, MinGW-w64):** GCC's `libgomp-1.dll` of the toolchain, with the
  DLLs it loads (`libwinpthread-1.dll`, `libgcc_s_seh-1.dll`), next to the modules under their own
  names (delvewheel finds nothing to copy in). The cpp-zarr and cpp-tiff libraries load the same
  file by that name, and Windows loads a DLL of a name once per process: one runtime for the three
  ([decisions/0011](decisions/0011-windows-toolchain.md)). The build also copies the toolchain's
  notices of them, as it ships them, into `petakit5d/_ext/licenses/` (THIRD_PARTY_NOTICES.md).
- **Windows, MSVC's wheels (not released):** MSVC's LLVM OpenMP runtime `libomp140.x86_64.dll`.
  The build copies it next to the modules when the toolset's redistributable folders have it;
  Visual Studio 2026's (the windows-2025 runners') don't, so delvewheel copies it into
  `petakit5d.libs/` under a mangled name, with the C++ runtime (`msvcp140.dll`), from the first
  folder on `PATH` that has them: on the runners System32's libomp140, and for the C++ runtime,
  unless the workflow puts the toolset's own redistributable one first, any program's copy that
  comes earlier (a JDK's 14.40 in the first trial, older than the 14.51 toolset, which Microsoft
  does not support and delvewheel warns of). All modules load the one copy of each. libomp140 is
  Microsoft's build of LLVM's runtime, so the build puts LLVM's two texts (the repository's
  `licenses/llvm-openmp/`, LLVM 21.1.8's, SHA-256 pinned) into `petakit5d/_ext/licenses/llvm-openmp/`.

### The GPU extra

`pip install "petakit5d[gpu]"` adds CuPy for CUDA 12, CUDA 12.9's runtime and NVRTC and cuFFT
11.0.8.103, MATLAB R2024b's, with which the GPU FFTs give MATLAB's bits
([decisions/0003](decisions/0003-gpu.md)), and on Linux x86-64 nvCOMP (below). The CUDA kernels are compiled at run time from the
sources in `petakit5d/_ext/cuda/`, so the wheels carry no GPU binaries, and without the extra
every CPU path works. The cuFFT pin can conflict with other packages that pin their own cuFFT
(PyTorch's CUDA wheels): an environment with both needs one of them installed with `--no-deps`.

**nvCOMP is in the extra since 1.0.0rc2, on Linux x86-64.** The extra takes
`cpp-tiff[gpu]>=1.9.0,<2` and `cpp-zarr[gpu]>=1.9.0,<2` there, whose own extras add NVIDIA's
nvCOMP (`nvidia-libnvcomp-cu12>=5,<7`; pip resolves 6.1.0.15 today, the version the GPU tests ran
with). The libraries' GPU paths decode and encode compressed zarr chunks and zstd and deflate tiff
strips with it; without it (another platform, or an install without the extra) the data take
the CPU route, with the same results ([guide/gpu_io.md](guide/gpu_io.md)). Only on Linux x86-64,
where the libraries' GPU paths run (their extras add nothing on macOS). It is NVIDIA's software
under NVIDIA's license, as the extra's CUDA libraries.

### FFTW (GPL): not in the repository, not on PyPI

The exact FFT add-on (FFTW 3.3.8, GPL-2.0-or-later) left the repository on 2026-12-01 (the
user's decision): the project builds, packages and publishes no FFTW, and CI tests none; the
release's exact run (step 3) uses libraries built outside the repository. PetaKit5D-Python keeps the
exact backend's loader, which uses such libraries (`PETAKIT5D_FFTW`,
[guide/install.md](guide/install.md)). The checks below find no FFTW symbol in the modules.

### Checks of every wheel before it is published

`tools/check_wheel.py` makes them, the same on every platform: it reads the binaries of all
three formats (ELF, Mach-O, PE) with the standard library alone, so any wheel can be checked on
any machine.

```
python tools/check_wheel.py [--forbid REGEX]... [--forbid-file FILE] [-q] <wheels, sdists or folders>
```

It prints each wheel's inventory (its bundled libraries, and the libraries and search paths of
its modules), then every finding, and exits with 0 if all are clean, 1 on a finding and 2 for an
archive it can't read. The distribution comes from the file name: `petakit5d`.

- **The tags:** the WHEEL file has the file name's tags; every binary is of the platform's format
  and architecture; the modules are built for the tags (abi3: `<group>.abi3.so`, or a `.pyd` that
  loads `python3.dll`; cp311: that version's suffix and `python311.dll`); no Mach-O file has a
  newer deployment target than the wheel's tag.
- **The bundled libraries:** the libraries besides the modules are the expected ones: Linux, the
  libgomp copy next to the modules alone; macOS, `.dylibs/libomp.dylib`; Windows, one
  `libomp140.x86_64.dll` (next to the modules, or delvewheel's copy in `petakit5d.libs/`) and
  delvewheel's copies of `msvcp140*.dll`, or, with modules that load MinGW-w64's
  `libgomp-1.dll`, that file, `libwinpthread-1.dll` and `libgcc_s_seh-1.dll` next to the modules
  under their own names. Every library a
  binary loads is in the wheel (found through its search path, or on Windows next to it or in
  `petakit5d.libs/`) or the system's: the C library, macOS's `/usr/lib` and `/System`, Windows'
  system DLLs, API sets and the Python DLL and C runtime every CPython ships. All modules load
  the same OpenMP runtime, so that a process has one.
- **The search paths:** every RUNPATH (Linux) is `$ORIGIN`, with no old-style RPATH; every
  LC_RPATH (macOS) starts with `@loader_path`; no install name is a folder outside the wheel.
- **No folder of the build machine:** every member's bytes (with ELF's compressed sections
  decompressed) and its name are searched, the approach of cpp-tiff's `check_wheel_paths.py`,
  for home and user folders, temporary build environments and Python's temporary folders,
  macOS's per-user temporary folders, cibuildwheel's folders and container, the CI runners'
  workspace and tool cache, Homebrew's prefix and Spack's stages, and `--forbid` patterns: a
  site's own names, which are kept outside the repository. Microsoft's redistributable DLLs
  (delvewheel's copies of `libomp140` and `msvcp140*`, by name) name the folders of Microsoft's
  own builds (`D:\a\_work\1\s\...`): when Microsoft's Authenticode certificate is on them, they
  get the `--forbid` patterns only. No compiled Python file is carried.
- **MinGW-w64's notices:** a Windows wheel whose binaries GNU ld linked (the linker version in their
  PE header: GNU ld writes its own, 2.x, MSVC's linker 14.x) carries the toolchain's notices that
  the build copies in, as text: GCC's `COPYING3` and `COPYING.RUNTIME`, MinGW-w64's runtime notice
  and winpthreads' `COPYING` in `petakit5d/_ext/licenses/`.
- **The bundled libraries' license texts:** every library the wheel carries has its license
  texts in the wheel: libgomp (Linux), `libgomp-1.dll` and `libgcc_s_seh-1.dll` (MinGW-w64)
  GCC's `COPYING3` and `COPYING.RUNTIME` in `petakit5d/_ext/licenses/gcc/`; libomp (macOS) and
  `libomp140` (MSVC) LLVM's `LICENSE.TXT` and Intel's ittnotify `LICENSE.txt` in
  `petakit5d/_ext/licenses/llvm-openmp/`; `libwinpthread-1.dll` winpthreads' `COPYING` in
  `petakit5d/_ext/licenses/winpthreads/`. Each text, and each of MinGW-w64's notices, must be one
  the check knows at its path by its SHA-256 (the values `cmake/Pk5dExtension.cmake` pins: GCC's,
  MinGW-builds GCC 12.2.0's, LLVM 21.1.8's), and the check prints each one's hash. A new runtime
  version's texts go into the check's table with it. A library the check knows no texts for
  fails, except MSVC's C++ runtime (`msvcp140*`), Microsoft's own code, with Microsoft's signature,
  which comes under Visual Studio's license terms. The paths of the texts of the wheel's own system
  (and MinGW-w64's notices, in a MinGW-w64 build), and only they, are left out of the search
  above: the texts are third-party ones, kept as their projects ship them (MinGW-w64's runtime
  notice cites a mailing-list URL that a site's node-name pattern can match); every other member
  is searched, a binary put at one of those paths too.
- **No FFTW** (GPL) in PetaKit5D-Python's binaries: no symbol `fftw*_` defined, no FFTW
  version string.
- **The license:** METADATA's `License-Expression` (`BSD-3-Clause`), and every `License-File`,
  the project's three among them, in `.dist-info/licenses/`.

For the source distribution: no build folders, compiled files or binaries,
no owner names in the tar headers, the license as above, and the folder check of the member
names and of PKG-INFO. Its other files are the repository's sources, where a build folder can be
named for a reason (the libomp search hints of `cmake/Pk5dOpenMP.cmake`, the check's own patterns
and test cases), so their contents get the `--forbid` patterns only.

### The wheel workflow

`.github/workflows/wheels.yml` builds all of it and keeps it as the run's artifacts; it
publishes nothing, uploads nothing anywhere else and uses no secret. It runs for a tag `v*`, for
a push to the branch `wheels-trial` (trial runs) and by hand (`workflow_dispatch`). Pushes to
`main` and `dev` don't run it.

| Job | Runners | Steps |
|---|---|---|
| `wheels` | ubuntu-24.04, macos-15, windows-2025 twice (MinGW-w64, the release's; MSVC) | cibuildwheel 4.3.5, run from the repository's root with `[tool.cibuildwheel]`: per Python the build, the repair, the audit of the abi3 wheel (`abi3audit --strict`) and the test command in a fresh environment; then the checks |
| `sdist` | ubuntu-24.04 | `python -m build --sdist`; a wheel built from the sdist alone (`pip wheel`, isolated), installed in a fresh environment and tested by the sdist's own smoke and OpenMP tests; the checks of both |

The artifacts are `petakit5d-<system>-<architecture>` and `sdist`, the release's wheels; MSVC's
Windows wheels are `petakit5d-Windows-X64-msvc`, which are not published. To
check wheels anywhere else, run
`python tools/check_wheel.py <folder>` from the repository's root; with the site's own names
(`--forbid-file`, a file outside the repository) on the lab's machines.

### First results (2026-11-19)

(The add-on's results below are from before it left the repository on 2026-12-01.)

- **Linux x86-64, on the cluster** (Apptainer, the pinned image, the recipe of the cpp-zarr and
  cpp-tiff wheels, the runner-like Ubuntu 24.04 for the sdist): the `cp311` and `cp312-abi3`
  wheels passed their test commands (27 passed each; the abi3 wheel also on CPython 3.14.5,
  27 passed) and `abi3audit --strict`, and the checks found nothing, with the site's names too:
  one bundled library, `libgomp-e985bcbb.so.1.0.0`; every module's RUNPATH `$ORIGIN`; no build
  folder; no FFTW symbol. The sdist has 836 files and no `cpp/fft/exact/`, and the wheel built
  from it passed the checks. The add-on's wheel passed its test and the checks after its build
  left FFTW's source folder out of the file names its assertions carry (they named the build's
  temporary folder).
- **macOS arm64, natively on a macOS 13.7 machine** (cibuildwheel 4.3.5 with python.org's
  CPythons): libomp 21.1.8 built for macOS 13.0; the `cp311` and `cp312-abi3` wheels
  (`macosx_13_0_arm64`) passed their test commands (15 passed, 12 skipped each; the abi3 wheel
  also on CPython 3.14), `abi3audit --strict` and the checks: one bundled library,
  `.dylibs/libomp.dylib`, which every module loads through `@loader_path`; no LC_RPATH left;
  every binary's deployment target 13.0; no build folder, after the core module's build
  information named libomp by its file name instead of its path. The add-on's
  `macosx_11_0_arm64` wheel passed its test and the checks.
- **GitHub, the first trial run** (all three systems, the workflow as above): the sdist, the
  Linux and macOS wheels and the add-on's Linux and macOS wheels passed every step. The Windows
  `cp311` and `cp312-abi3` wheels were built, repaired, audited and passed their test commands
  (the abi3 wheel also on CPython 3.14); delvewheel had copied in `libomp140.x86_64.dll` (Visual
  Studio 2026 has none in its redistributable folders) and the system's `msvcp140.dll` 14.40,
  older than the toolset (14.51). The checks then expected the build's placement of libomp140
  and took the folders of Microsoft's own builds in those two DLLs for the runner's; both are
  handled as described above. The add-on's Windows job had run its steps in PowerShell.
- **GitHub, the second trial run:** every job passed but the add-on's Windows wheel. The Windows
  `cp311` and `cp312-abi3` wheels passed their test commands (15 passed, 12 skipped each; the
  abi3 wheel also on CPython 3.14), `abi3audit --strict` and the checks: libomp140 (System32's)
  and `msvcp140.dll` 14.51.36247 (the toolset's) bundled by delvewheel, Microsoft-signed, the one
  OpenMP runtime of all modules. The add-on's Windows wheel passed its test (`fftw-3.3.8-sse2-avx`
  from both libraries; FFTW's file names trimmed by MSVC too), but delvewheel had copied in
  `vcruntime140.dll`, which a `py3` wheel's delvewheel doesn't know CPython ships: it is excluded
  now.
- **GitHub, the third trial run:** every job passed, on all three systems: the wheels' test
  commands (Linux 27 passed for each Python; macOS and Windows 15 passed, 12 skipped), the abi3
  audits, the sdist with the wheel built from it, the add-on's three wheels, and the checks of
  every wheel and the sdist.
- Before: the abi3 wheel, installed into a fresh environment on a machine of another CPU
  generation than the build's, passed the full CPU suite with and without the golden store and
  with the add-on's wheel installed, and installed with its dependencies from PyPI on CPython
  3.14 it passed the FFT, core, deskew and decon tests.

## Licenses

PetaKit5D-Python is BSD-3-Clause. **No code under the GPL without the GCC Runtime Library Exception
is in its wheels**: the GCC runtime parts that are linked or carried are under the GPL with that
exception, which allows shipping them with code under any license.

### In the wheels

| Component | Where | License |
|---|---|---|
| PetaKit5D-Python (Python, C++, CUDA sources) | everything | BSD-3-Clause |
| pocketfft | compiled into the `fft` module | BSD-3-Clause |
| nanobind and its `tsl::robin_map` | compiled into every module | BSD-3-Clause; MIT |
| fdlibm and FreeBSD msun algorithms | `matlabcompat.elementary`, `matlabcompat.special` (`erf`, `erfc`), `kernels.ops` (`complex_abs`: msun's `hypotf`), the `core` module's complex abs (`cpp/core/ops/ops_abs.cpp`), the `decon`, `detection` and `resize` modules | the Sun notice ("freely granted, provided that this notice is preserved"), kept in the sources and `THIRD_PARTY_NOTICES.md` |
| normxcorr3 (Daniel Eaton's, the method of J. P. Lewis) | `kernels.xcorr`, the `xcorr` module | BSD-3-Clause (`THIRD_PARTY_NOTICES.md`) |
| MINPACK-1 (Levenberg-Marquardt) | the `detection` module's fit (`cpp/detection/mexfit.hpp`) | the Minpack notice (University of Chicago, 1999; BSD-style with an acknowledgment clause), in the sources and `THIRD_PARTY_NOTICES.md` |
| libstdc++, libgcc (Linux) | linked statically | GPL-3.0 with the GCC Runtime Library Exception |
| libgomp (Linux) | `petakit5d/_ext/libgomp-6a29c32d.so.1.0.0` | GPL-3.0 with the GCC Runtime Library Exception; GCC's texts in `petakit5d/_ext/licenses/gcc/` |
| libomp (macOS) | `petakit5d/.dylibs/` | Apache-2.0 with LLVM exceptions, parts under the legacy LLVM licenses (NCSA, MIT); Intel's ittnotify code compiled in, BSD-3-Clause; LLVM's `openmp/LICENSE.TXT` and ittnotify's `LICENSE.txt` in `petakit5d/_ext/licenses/llvm-openmp/` |
| libgomp-1, libgcc_s_seh-1 (Windows, MinGW-w64); libstdc++, libgcc linked statically | `petakit5d/_ext/` | GPL-3.0 with the GCC Runtime Library Exception; the toolchain's texts in `petakit5d/_ext/licenses/gcc/` |
| MinGW-w64's runtime (linked statically), winpthreads (`libwinpthread-1.dll`) (Windows, MinGW-w64) | the modules; `petakit5d/_ext/` | the mingw-w64 project's BSD-style license with its parts' notices; MIT with a BSD notice: the toolchain's texts in `petakit5d/_ext/licenses/mingw-w64/` and `winpthreads/` |

MSVC's Windows wheels, which are built and checked but not published, carry `libomp140` and
MSVC's C++ runtime instead (`petakit5d.libs/`, or `petakit5d/_ext/`), under Microsoft's
redistributable terms (the Visual Studio that builds them: 2026 on the windows-2025 runners).
`libomp140` is Microsoft's build of LLVM's OpenMP runtime, with Intel's ittnotify code (its
version resource and strings say so), so these wheels carry LLVM's two texts as the macOS wheels
do (`petakit5d/_ext/licenses/llvm-openmp/`, the repository's `licenses/llvm-openmp/`); the C++
runtime is Microsoft's own code and carries none.

### Required packages

| Package | License | Bundles (their wheels) |
|---|---|---|
| NumPy | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | OpenBLAS (BSD-3-Clause) |
| SciPy | BSD-3-Clause | OpenBLAS (BSD-3-Clause), libgfortran (GPL-3.0 with the GCC Runtime Library Exception), libquadmath (LGPL-2.1) |
| scikit-image | BSD-3-Clause | - |
| networkx, tifffile, lazy-loader (scikit-image's) | BSD-3-Clause | - |
| imageio (scikit-image's) | BSD-2-Clause | - |
| pillow (scikit-image's) | MIT-CMU | libjpeg-turbo, libpng, libtiff, libwebp, libavif, freetype, harfbuzz, brotli, lcms2, zlib, libXau, ... (permissive) |
| packaging (scikit-image's) | Apache-2.0 OR BSD-2-Clause | - |
| h5py | BSD-3-Clause | HDF5 (BSD-3-Clause-like), libaec and libsz (BSD-2-Clause) |
| cpp-zarr, cpp-tiff | BSD-3-Clause (their repositories' `LICENSE`; the 1.8 and 1.9 wheels declare `License-Expression: BSD-3-Clause` with their license files) | their library, with its compression libraries linked in (cpp-zarr 1.8.2 and later: zlib-ng 2.0.7, Zlib, in place of zlib 1.3.1; from 1.8.3 a static library of cpp-zarr's own, the same license files, also in 1.8.4 and 1.9.0; cpp-tiff 1.9.0 the same license files as 1.8.2, and 1.9.1 too but for its `THIRD_PARTY_NOTICES.md`, which now names the libgomp file its Linux wheels carry), each listed in the wheel's `THIRD_PARTY_NOTICES.md`; libgomp (GPL-3.0 with the GCC Runtime Library Exception) |

### Optional extras

| Extra | Packages | Licenses |
|---|---|---|
| `gpu` | cupy-cuda12x; cuda-pathfinder, and with CuPy 14.3.0 and later cuda-bindings, cuda-core and nvmath-python; nvidia-cuda-runtime-cu12, nvidia-cuda-nvrtc-cu12, nvidia-cufft-cu12; on Linux x86-64 the `gpu` extras of cpp-tiff and cpp-zarr, nvidia-libnvcomp-cu12 | MIT; Apache-2.0; NVIDIA's proprietary licenses (the CUDA EULA, and nvCOMP's License Agreement for NVIDIA Software Development Kits: not open source, installed by the user from PyPI, never bundled) |
| `figures` | matplotlib | PSF-based (matplotlib's own) |
| `n5` | numcodecs | MIT |
| `formats` | nd2; on Python 3.12 and newer czifile, imagecodecs | BSD-3-Clause |
| `imaris` | parallel-imaris-writer (its wheels bundle ImarisWriter, HDF5, LZ4, zlib, private copies of the cpp-tiff and cpp-zarr readers with their compression libraries, pybind11's module code and libgomp; listed in its `THIRD_PARTY_NOTICES.md`; 1.4.0 and 1.5.0: HDF5 2.3.0, zlib 1.4, the readers of cpp-tiff 1.9.0 and cpp-zarr 1.9.0, whose zlib-ng 2.0.7 it lists) | Apache-2.0 (ImarisWriter Apache-2.0; HDF5 BSD-3-Clause (2.3.0; 1.14.6 had HDF5's BSD-3-Clause-style terms); the readers and their libraries BSD, MIT, Zlib and libtiff licenses; libgomp GPL-3.0 with the GCC Runtime Library Exception) |
| `basic` | basicpy (with `--no-deps`), torch, torch-dct, hyperactive, pooch, pydantic, dask, tqdm | MIT; BSD-3-Clause; MIT; MIT; BSD-3-Clause; MIT; BSD-3-Clause; MPL-2.0 and MIT |
| `test`, `dev` | pytest, pytest-timeout, ruff | MIT |

The table is checked at each release from the installed packages' metadata (`License-Expression`,
the license classifiers) and their bundled libraries (`*.libs/`, `.dylibs/`).

## The new repository

On 2026-12-01 the package moved, with its history, into a repository of its own,
https://github.com/abcucberkeley/PetaKit5D-Python. This repository holds the port, and all port
work happens here. The MATLAB PetaKit5D repository stays the reference: the oracle trees that the
references are made from (`PETAKIT5D_ORACLE_DIR`) are checkouts of it at the commit
`ORACLE_COMMIT` names.

### How it moved

```
git filter-repo --preserve-commit-hashes --path python/ --path .github/workflows/python.yml \
    --path .github/workflows/wheels.yml --path-rename python/:
```

- **The filter:** `python/` and the two workflows of PetaKit5D's `test` branch at 0114e4a, with
  `python/` as the root: 381 commits, every commit that touched them, with its authors, dates
  and messages.
- **The checks:** the commit count against
  `git rev-list --count 0114e4a -- python .github/workflows/python.yml .github/workflows/wheels.yml`
  in PetaKit5D; every commit's tree, its authors and its dates against its original, one for
  one; every message exactly as in PetaKit5D (`--preserve-commit-hashes`), so every commit hash
  a message names, of a MATLAB commit or a port commit, is PetaKit5D's; the confidentiality scan
  over the whole history (every blob and message), not only the last tree.
- **The merge:** the filtered history was merged onto the new repository's initial commit.
- **The layout commit:** the workflows in the new layout: no `working-directory: python` and no
  `paths:` filters; the tests run on pushes to `main` and `dev` and on pull requests; the
  artifacts' paths and the Slurm config's path without `python/`; `.github/` left out of the
  source distribution.
- **Then** the texts' paths (`pip install .`, `docs/...`) and `[project.urls]`, in one commit.

### What moved

| What | How |
|---|---|
| `python/` with its history | the filter above; `python/` became the root |
| the CI workflow (`.github/workflows/python.yml`) and the wheel workflow (`wheels.yml`) | in the same filter, with their history; then the layout commit |
| the oracle manifests (`tests/**/*.oracle.json`) | with the history: they carry the MATLAB references that CI compares with |
| the oracle harness (`tests/oracle_matlab`: the MATLAB side and `ORACLE_COMMIT`) | with the history. Making new references needs an oracle tree: a checkout of the MATLAB PetaKit5D repository at the commit `ORACLE_COMMIT` names (`PETAKIT5D_ORACLE_DIR`) |
| the golden store (the full MATLAB outputs, `PETAKIT5D_GOLDEN_DIR`) | not in git; CI does not need it. kept local; the user's decision of 2026-11-19 (published as a versioned archive keyed by the oracle commit only if another site needs it) |
| the demo data (`PETAKIT5D_DEMO_DATA`) | not in git, as before |
| docs, examples, benchmarks, the lock files, the MATLAB test map | with the history |
| the exact FFT add-on (FFTW, GPL) | moved with `python/` (the user, 2026-11-19), then left the repository on 2026-12-01 (the user's decision; its folder stays in the history). The exact backend's loader stays |

### What stayed in PetaKit5D

The MATLAB code, its tests (`tests/`), demos, `mcc/`, `setup.m`, `third_parties/` and the MATLAB
workflow (`tests.yml`). PetaKit5D's `python/` is frozen at 0114e4a; its copies of `python.yml`
and `wheels.yml` stay there until the user decides otherwise. The compiled MATLAB package is
retired after the port's first release; `pk5d-master` and `pk5d mcc-shim` replace it for
PetaKit5D-GUI and PyPetaKit5D. PetaKit5D's README gets no pointer to this repository for now
(the user, 2026-11-19).

## The release checklist

### The order of the work

The steps below are grouped by subject and keep their numbers, which other texts name. The work goes
in this order:

1. **On `dev`:** every change goes to `dev`, by itself or through a pull request; `main` gets nothing
   but releases. There: the libraries, their floors and lock files (step 1), the licenses (step 6), and
   the first runs of the suites, the GPU tests and the speed check (step 3), until nothing is left to fix.
2. **The release commit, on `dev`:** the date of the extras' check (step 3), and then the version, the install
   advice and `AGENTS.md`'s line (step 2) in one last commit. The release notes are written and
   reviewed ("Release notes", below).
3. **The release commit is checked:** pushed to `dev`, its CI is green, and the suites and GPU tests of
   step 3 pass on it. A trial of the wheels, if wanted, is a merge of it into `wheels-trial`, which has
   commits of its own, so that no push there is forced (step 4). Whatever needs a fix starts again
   at 1: the last commit is then the release commit, with the same version, as nothing was tagged.
4. **`dev` reaches `main`,** on a maintainer's go for this release: `main` is fast-forwarded to the release
   commit, without a merge commit and without a new commit, so that `main`'s commit is the one that
   was checked, and pushed:

   ```sh
   git fetch origin
   # (the push only if main has no commit that the release commit lacks)
   git merge-base --is-ancestor origin/main <release commit> && git push origin <release commit>:refs/heads/main
   ```

   Never with force. If `main` has a commit that `dev` lacks, it is merged into `dev` first, and the
   release commit is made anew after it. `dev` may go on meanwhile: the commit is named, not the branch.
5. **The tag:** once the CI of `main`'s push is green, `vX.Y.Z` (or `vX.Y.ZrcN`) on that commit of `main`.
   It starts the wheel workflow (step 4), whose artifacts are the wheels that are published (step 5
   checks its source distribution).
6. **TestPyPI,** and the published wheels on GPUs (step 8).
7. **The GitHub release** of the tag (step 11).
8. **PyPI,** and the check of an install from there (step 8).
9. **`dev` goes on** with the next version's `.dev0` (step 2's file), as its first commit after the release.

A tag that was pushed and a version that was uploaded are never moved or replaced: a fault found
from 5 on is fixed on `dev` and released as the next candidate or version.

### The steps

1. **The libraries (user):** cpp-tiff 1.8.0 and cpp-zarr 1.8.0 were published on 2026-12-01, from
   the pinned image, and the floors moved to them (dependencies, build requirements and the lock
   file): their Linux wheels still bundle `libgomp-e985bcbb.so.1.0.0`, the same file, the OpenMP
   runtime tests pass against them, and the macOS crash of the 1.7.3 wheels is gone. Their 1.8.1
   (zstd 1.6.0, a security release) followed the same day, and the floors and the lock file moved
   to it the same way. **cpp-zarr 1.8.2** was published on 2026-12-03 (20 wheels, no sdist): on
   Windows, files opened non-inheritable, moves and removes retried for up to 2 s and random
   temporary names; on all systems a v2 `.zarray` that can't be written whole is an error and
   the old file is kept; one zlib, zlib-ng 2.0.7 (Zlib license) in place of zlib 1.3.1. The floor
   and the lock file moved to it the same day (the user's approval); cpp-tiff stays at 1.8.1.
   Its Linux wheels still bundle `libgomp-e985bcbb.so.1.0.0`, the same file as cpp-tiff's 1.8.1
   and cpp-zarr's 1.8.1 (one SHA-256), and the OpenMP runtime tests pass against it.
   **cpp-zarr 1.8.3** followed on 2026-12-04 (20 wheels, no sdist): a sparse write whose all-zero
   chunk's old file can't be removed is an error ("Cannot remove the chunk file ..."; 1.8.2 left
   the old data there silently), and so is a conversion to v3 whose `.zarray` can't be removed
   (the array stays v2); on Windows, extended-length paths (`\\?\`) work and `libcppZarr.dll`
   no longer exports zlib's functions; zlib-ng 2.0.7 is cpp-zarr's own static library. The floor
   and the lock file moved to it the same day (the user's approval); cpp-tiff stays at 1.8.1. Its
   Linux wheels bundle the same `libgomp-e985bcbb.so.1.0.0` (one SHA-256) and carry 1.8.2's
   license files, and the OpenMP runtime tests pass against it.
   **cpp-zarr 1.8.4** followed on 2026-12-07 (20 wheels, no sdist): a chunk file that opens but
   can't be read (a folder in its place, a read error of the storage) is an error that names it
   ("The chunk file <path> could not be opened (Is a directory)", "... could not be read ..."),
   where 1.8.3 read the chunk as the one before it or failed with "Read error: std::bad_alloc"
   and crashed the thread's next read; a write or read whose buffer could not be allocated no
   longer crashes the thread's next one; on Windows a file another handle holds is named "in
   use" in place of "Permission denied". The port reads with `out=`, so its reads raise the
   library's message (`cppzarr.read_zarr` without `out` and `read_zarr_batch` keep "Failed to
   read the zarr file"). The floor and the lock file moved to it the same day (the user's
   approval, with Parallel_Imaris_Writer 1.3.0 below); cpp-tiff stays at 1.8.1. Its Linux wheels
   bundle the same `libgomp-e985bcbb.so.1.0.0` (one SHA-256) and the same license files (only
   the notices' pybind11 sentence names 1.8.4), and the OpenMP runtime tests pass against it.
   **Parallel_Imaris_Writer 1.2.0** was published on PyPI on 2026-12-02, before PetaKit5D-Python,
   which waits for it: the `imaris` extra requires `parallel-imaris-writer>=1.2.0`, and the install
   line that the Imaris conversion's error prints must work. It has wheels only (no sdist), 20 of
   them: CPython 3.9 to 3.14 on manylinux_2_28 x86_64, win_amd64 and macosx_13_0_arm64, and 3.14t on
   Linux and macOS. Installed from PyPI into the pinned environment (the hashes in
   `requirements/linux-x86_64-py312-imaris.txt` are PyPI's), the Imaris tests and their oracle
   cases pass on the reference cluster with and without the golden store; its Linux wheel
   bundles `libgomp-e985bcbb.so.1.0.0`, the same file as cpp-tiff's 1.8.1 and cpp-zarr's 1.8.2 and 1.8.3 wheels
   (one SHA-256), and a process maps that one OpenMP runtime after a conversion, so the expected
   failure of that test is gone. CI installs the extra in every test job of the matrix
   (`testing.md`). Its Linux wheels must keep bundling the same libgomp file as cpp-tiff's and
   cpp-zarr's (record 0008, "Drift"): check it again whenever any of the three moves.
   **Parallel_Imaris_Writer 1.3.0** followed on 2026-12-06 (20 wheels, no sdist, the same
   Pythons and systems), and the extra's floor, the imaris lock file (hashes PyPI's) and the
   version the conversion requires at run time moved to it on 2026-12-07, with cpp-zarr 1.8.4
   (the user's choice). It is built with HDF5 2.3.0, zlib 1.4, and readers of cpp-tiff 1.8.1 and
   cpp-zarr 1.8.3 (zstd 1.6.0 in every reader, macOS's included); on Windows the paths it builds
   use `/` (its file lists, `timepoints.txt`, its output and temporary names; a folder that
   starts with `\\?\` or `\\.\` keeps `\`), its final rename waits up to 2 s for a file
   another program holds, and `*` and `?` in its program's arguments are no longer expanded. The
   port wrote `/` there already (parity row F10) and does not run the program. Its files equal
   1.2.0's but for the writer's `Version` (the 28 oracle cases of its command line made again,
   and the same file size, datasets, chunks and filters in a direct conversion; parity
   `tools.md`). Its Linux wheel bundles the same `libgomp-e985bcbb.so.1.0.0` (one SHA-256), and
   the Imaris tests, their oracle cases and the one-runtime test pass against it.
   **Parallel_Imaris_Writer 1.3.1**, a patch release, followed on 2026-12-07 (20 wheels, no sdist,
   the same Pythons and systems), and the extra's floor, the imaris lock file (hashes PyPI's) and
   the version the conversion requires at run time moved to it the same day (the user's choice,
   the floor for the first release). It fails a conversion when the storage fails the read of a
   Zarr chunk file that opened, where 1.3.0 could write the chunk the same thread had read before
   it, without an error, and a Zarr read that failed for want of memory (or a folder in a chunk
   file's place) no longer makes the next Zarr conversion in the process crash. It bundles the
   readers of cpp-zarr 1.8.4 (the wheels' only changes against 1.3.0 are that reader, the
   writer's library, the cpp-zarr license folder and the notices' cpp-zarr lines) and cpp-tiff
   1.8.1. Its files equal 1.3.0's but for the writer's `Version` (the 28 oracle cases made again,
   and direct conversions from TIFF and Zarr; parity `tools.md`), its Linux wheel bundles the same
   `libgomp-e985bcbb.so.1.0.0` (one SHA-256), and the Imaris tests, their oracle cases and the
   one-runtime test pass against it.
   **cpp-tiff 1.8.2** was published on 2026-12-09 (20 wheels, no sdist: CPython 3.9 to 3.14 on
   manylinux_2_28 x86_64 and macosx_13_0_arm64, 3.14t on both, and 3.9 to 3.14 on win_amd64), and
   the floor and the lock file moved to it the same day (the user's choice), with NumPy 2.5.5 in
   the lock file. A child made by `fork()` no longer hangs at its first call of more than one
   thread (every earlier release could): it runs its regions on a thread of its own in the child,
   so such calls take a little longer there (cpp-tiff's measurements: up to 1.45 times on 24
   cores, 4.9 times on 48, for calls under a millisecond on every core). The port's workers are
   not forked without exec (the local pool and the Slurm jobs start new interpreters, and the task
   runners run tasks in their own process), so they don't meet it. Parallel_Imaris_Writer 1.3.1
   keeps its own copy of cpp-tiff 1.8.1's reader (no fork fix); the port calls it in the task's
   own process, and a conversion worked in a child forked after the parent's conversion (3 of 3,
   with and without the package loaded first). Its release notes say a
   crafted ImageJ-style file no longer has other bytes read as image data or written past the
   output (the read fails; the library prints "File ... ends before its image data does", and
   the exception is the usual "the file is damaged or uses an unsupported layout"). With
   cpp-tiff's own crafted stacks (its `python/tests/test_python.py` at v1.8.2), the port's
   `io.read_tiff` on 1.8.1 returned the file's header bytes as a slice of a BigTIFF stack whose
   data offset wraps past 2^64, and a process reading a stack whose `images=` (2^52 + 1) wraps
   the output's size died (SIGSEGV); on 1.8.2 every crafted stack raises. No test or path of the
   port writes such files. It adds the GPU API (`read_tiff(out=, gpu=, stream=)`,
   `read_tiff_batch`, `write_tiff` of GPU data, `gpu_available()`, `gpu_nvcomp_version()`,
   `gpu_release_buffers()`) and the `cpp-tiff[gpu]` extra (nvCOMP, `nvidia-libnvcomp-cu12>=5,<7`,
   for zstd and deflate strips on the GPU). Its Linux wheels bundle the same
   `libgomp-e985bcbb.so.1.0.0` (one SHA-256) and the same license files, `libcppTiff` needs
   `libdl.so.2` too (it loads the CUDA driver and nvCOMP when asked), and the OpenMP runtime and
   fork tests pass against it, as do the GPU tests on a Volta, an A100 and a Blackwell GPU with
   nvCOMP and without it.
   **cpp-tiff 1.9.0 and cpp-zarr 1.9.0** were published together on 2026-12-09 (25 wheels each,
   no sdist: CPython 3.9 to 3.15 on manylinux_2_28 x86_64, macosx_13_0_arm64 and win_amd64, and
   3.14t and 3.15t on Linux and macOS), and the floors (`>=1.9.0,<2` for both, in the
   dependencies and in `[build-system]`) and the lock file moved to them the same day (the
   user's choice, for 1.0.0rc2). They are built in a new image, manylinux_2_28 2026.10.26-1,
   pinned by its digest, and their Linux wheels bundle its libgomp (8.5.0-29) as
   `libgomp-6a29c32d.so.1.0.0`, SHA-256 `2aa03778...abe21c465`, in place of
   `libgomp-e985bcbb.so.1.0.0`: a 1.9.0 of one beside an earlier release of the other would map
   two OpenMP runtimes, so they move together, and the port's `[tool.cibuildwheel.linux]` image
   moved to the same digest (decision 0008). The new file has the old one's symbols and version
   nodes; a build against the 1.9.0 wheels links and carries it, and the OpenMP runtime and fork
   tests pass against it. Both raise `GpuError` (a `RuntimeError`) with `work_may_still_run` for
   failures of their GPU paths (cpp-tiff 1.9.0 also for CuPy's out-of-memory error in
   `read_tiff(gpu=True)`), and after a timeout every GPU call of the process fails at once until
   that work ends; cpp-zarr's GPU path no longer needs nvCOMP (the data take the CPU route inside
   it; `CPPZARR_GPU_STRICT=1` fails instead), and its `gpu_nvcomp_version()` says whether it has
   it. Their `gpu` extras (`nvidia-libnvcomp-cu12>=5,<7`, not on macOS) are in the port's `gpu`
   extra on Linux x86-64 since then ("The GPU extra"). Their license files are 1.8.2's and
   1.8.4's (cpp-zarr's notices changed); the Linux wheels are tagged `manylinux_2_26` as well,
   as 1.8.2's and 1.8.4's were. Their CPU paths are as fast as 1.8.2's and 1.8.4's, and
   cpp-zarr's GPU reads take 0.54 to 0.99 of 1.8.4's time (the libraries' measurements). The
   io_cross reference was made again (its key holds the versions; only the MATLAB timing in the
   detail text differs). **Parallel_Imaris_Writer 1.3.1** still bundled `libgomp-e985bcbb.so.1.0.0`
   with its own cpp-tiff 1.8.1 and cpp-zarr 1.8.4 readers: a process that converted to Imaris
   mapped two OpenMP runtimes, and the one-runtime test after a conversion
   (`tests/tools/test_imaris.py`) failed with it until Parallel_Imaris_Writer 1.4.0, below (record
   0008, "Drift").
   **cpp-tiff 1.9.1** was published on 2026-12-10 (25 wheels, the Pythons and systems of 1.9.0's),
   and the lock file moved to it the same day; the floor stays `>=1.9.0,<2`, as the port needs
   none of its changes. Its Linux wheels bundle the same `libgomp-6a29c32d.so.1.0.0` (one
   SHA-256), `libcppTiff` needs the same libraries and exports the same 317 names, and the Python
   wrapper is 1.9.0's file, so the API is unchanged; cpp-zarr stays at 1.9.0. Its changes:
   C++ `getImageSize` and MATLAB `getImageSizeMex` report the slices the readers read for
   single-directory ImageJ stacks (they reported 1, or a tiled file's `images=` count);
   `get_image_shape`, which the port calls, already did, and the oracle's MATLAB side uses
   PetaKit5D's own mex, so only the io_cross reference was made again (its key holds the
   versions). GPU reads that decode strips on the host under a `CPPTIFF_GPU_KEEP_MB` cap below
   about 171 MB stage parts of 64 MB, and some pinned staging buffers are kept between reads (each
   at most the cap, two for each read under way); the port sets no such cap. A GPU setup error
   returned again within 3 s says that it is an earlier attempt's, still a `GpuError` starting
   `GPU: `; `gpu/io.py`'s classification does not depend on that text (a test in
   `tests/gpu/test_gpu_tiff.py` checks it). On Windows `libcppTiff.dll` exports 216 names instead
   of 938 (cpp-tiff's functions and libtiff's API): the port's modules import nothing from it
   (the import tables of both Windows toolchains' wheels), so nothing needs relinking. The CPU
   suites, the OpenMP runtime and fork tests and the GPU stand-in tests pass against it.
   **Parallel_Imaris_Writer 1.4.0** was published on 2026-12-10 (25 wheels, no sdist: CPython 3.9
   to 3.15 on manylinux_2_28 x86_64, macosx_13_0_arm64 and win_amd64, and 3.14t and 3.15t on Linux
   and macOS), and the extra's floor (`>=1.4.0,<2`), the imaris lock file (hashes PyPI's) and the
   version the conversion requires at run time moved to it the same day. It bundles the readers of
   cpp-tiff 1.9.0 and cpp-zarr 1.9.0, and its Linux wheels bundle their
   `libgomp-6a29c32d.so.1.0.0` (one SHA-256), so a process that converts to Imaris maps one
   OpenMP runtime again (the one-runtime test passes). An ImageJ stack saved as one uncompressed
   TIFF directory followed by its slices (ImageJ, Fiji and tifffile's `imagej=True` for stacks of
   4 GiB or more; tifffile's `truncate=True` for any) is converted with all its slices: 1.3.1 and
   earlier converted its first slice only, with no error, although the port's size check (MATLAB's
   `getImageSize`) counted them all (`docs/guide/imaris.md`, a test in
   `tests/tools/test_imaris.py`). Its other files equal 1.3.1's but for the writer's `Version` (the
   28 oracle cases of its command line made again, and direct conversions from TIFF and both Zarr
   layouts; parity `tools.md`); no API or option changed. The wheels' license files are 1.3.1's,
   with the readers' folders and the notices' lines naming 1.9.0.
   **For 1.0.0rc2** (the user's choice of 2026-12-09): cpp-tiff 1.9.1 in the lock file (the floor
   1.9.0), cpp-zarr 1.9.0 and
   Parallel_Imaris_Writer 1.4.0, with the floors and lock files as above. rc2
   is the first release that reads into GPU memory and writes from it with both (decision 0013):
   its GPU tests ran against the published 1.9.0 wheels with nvCOMP 6.1.0.15 (the `gpu` extra's),
   `PETAKIT5D_GPU_IO=required` and both libraries' `GPU_STRICT`, on a Volta and an A100 GPU with
   nothing failed, and the release commit's GPU runs covered cpp-tiff 1.9.1; on a Blackwell GPU
   only an earlier build of rc2 ran them (the maintainers released without that run).
   **For 1.0.0rc3**: the libraries, floors and lock files of rc2. The `gpu` extra's ranges are
   rc2's too, and a new install takes CuPy 14.3.0 for it ([0003](decisions/0003-gpu.md)).
   **For 1.0.0rc4**: rc3's libraries, floors, lock files and `gpu` extra. The `formats` extra asks
   for czifile and imagecodecs from Python 3.12 on, so that it installs on 3.11 as well.
   **Parallel_Imaris_Writer 1.5.0** was published on 2026-12-23 (25 wheels, no sdist, the Pythons and
   systems of 1.4.0's), after rc4, and the extra's floor (`>=1.5.0,<2`), the imaris lock file (hashes
   PyPI's), the version the conversion requires at run time and the date of `tools/check_extras.py`
   moved to it the same day. It converts a box of TIFF files of different sizes right, keeps the
   volume tasks of two threads apart and ends with every single and uint32 volume, so the port's way
   around the first (rc4's), its lock and its known limits are gone (`docs/guide/imaris.md`; parity I7).
   Its files have 1.4.0's content but for what the notes' Fixes name, with the chunks in another order
   (parity `tools.md`, "1.5.0 against 1.4.0"); it writes large images faster. It refuses inputs
   whose size or type changes during a conversion, or that are written again between the volume
   tasks, a folder given twice through a link, and voxel sizes that are 0 or infinite as 32-bit
   floats; the port gives those errors, the last one before anything is made. It bundles the same
   readers and libraries as 1.4.0 and the same `libgomp-6a29c32d.so.1.0.0` (one SHA-256), and the
   OpenMP runtime tests pass with it.
   **For 1.0.0rc5**: rc4's libraries, `gpu` and `formats` extras, with Parallel_Imaris_Writer 1.5.0
   as above (cpp-tiff 1.9.1 and cpp-zarr 1.9.0 are still the newest on 2026-12-27).
2. **The version** (in the release commit, after step 3's first runs): `src/petakit5d/_version.py` to
   `1.0.0rcN` (then `1.0.0`). The install advice
   in `README.md`, `docs/guide/install.md` and `AGENTS.md` names it, `"petakit5d>=1.0.0rcN"`: raise
   it for a candidate, drop the specifier at 1.0.0 (`tests/release/test_version_advice.py` fails
   until then). `AGENTS.md`'s "Checked against release" line names it too, once the file was reread
   and followed against the release (`tools/check_agents_md.py` fails until then).
3. **The suites, green:** the full CPU suite with and without the golden store, the suite with the
   exact backend on FFTW libraries built as records 0002 and 0006 describe (MATLAB's bits; the
   libraries are not part of the project), the GPU tests on a Volta, an A100-class and a Blackwell
   GPU, and the CI on Linux, macOS and Windows, all on the release commit. The GPU tests run with
   nvCOMP installed and `PETAKIT5D_GPU_IO=required`, so that a file or result that should go
   through the GPU and fell back to the CPU fails them (with cpp-zarr 1.8.4 also
   `CPPZARR_GPU_TIMEOUT=600`: its clock counts the GPU work a read waits for first).
   - **The GPU I/O speed check** (`off`, `on`, `read` and `auto`, by the standard method) is run
     again after any change to `gpu/io.py`, `gpu/zarr.py`, `gpu/tiff.py`, `gpu/io_rule.py` or
     `rl_gpu`'s post-processing since the last one.
   - **The extras against today's PyPI:** `python tools/check_extras.py --latest` (needs `uv`)
     resolves every extra on every supported Python and system. CI checks them on PyPI as of the
     date `AS_OF` in the tool, so only this run sees later uploads. When it passes, then raise the
     date to the time of the run, before the release commit.
4. **The wheels:** the wheel workflow's run for the release tag is green (a `wheels-trial` run of the
   release commit before it shows most faults, but its wheels are not published): every wheel of the
   matrix passes its test command
   and the checks; one Linux wheel installed into a fresh environment on another machine passes
   the full CPU suite; the wheels that are published are that run's artifacts.
   - **The Windows toolchain:** MinGW-w64's (the user, 2026-11-21:
     [decisions/0011](decisions/0011-windows-toolchain.md)): the artifacts `...-Windows-X64`. MSVC's
     wheels (`...-Windows-X64-msvc`) are the check of a source build with Visual Studio: they
     pass the same tests and checks, and are not published.
5. **The source distribution:** the same run's `sdist` job: no build folders, and a wheel built from
   it alone passes the smoke tests. It is a check that the source builds on its own; the sdist is
   not published (step 8).
6. **The licenses:** the tables above against the installed packages' metadata; new bundled
   libraries go into `THIRD_PARTY_NOTICES.md`, and their license texts into the wheels and the
   check's profile (`tools/check_wheel.py` fails a library it knows no texts for).
7. **The new repository:** done on 2026-12-01 (above): the move with the history, the
   workflows' layout, `[project.urls]`. The CI's first runs there passed (Linux and Windows gate;
   macOS reports, see `platforms.md`), and so did the wheel workflow.
8. **Publishing:** `petakit5d` alone (no FFTW package), its wheels only, with no sdist, as the
   lab's other projects publish (the user, 2026-12-02). They are uploaded with twine from a
   maintainer's machine with the project's API tokens (never a CI secret): to TestPyPI first, and
   to PyPI after the GitHub release (step 11), after the libraries and PIW
   (Parallel_Imaris_Writer) (the user's decision of 2026-12-01). The history's authors and their
   e-mail addresses stay as they are, and so does `[project] authors`.
   - **The published wheels on GPUs:** after the upload to TestPyPI and before the GitHub release,
     on a node of each GPU kind of step 3, in a fresh environment, `petakit5d` from TestPyPI
     alone and everything else from PyPI (TestPyPI is never an index for dependencies: a package
     of the same name there need not be PyPI's):

     ```
     pip install --no-deps --index-url https://test.pypi.org/simple/ petakit5d==1.0.0rcN
     pip install --index-url https://pypi.org/simple/ "petakit5d[gpu,test,formats]==1.0.0rcN"
     ```

     (the second line finds `petakit5d` installed and takes its dependencies and the `gpu`
     extra's from PyPI, nvCOMP among them). Then `python -m pytest -m gpu` from a
     copy of the release commit's `tests/`, with no source tree on the path (`petakit5d` must be
     imported from the environment's site-packages, at the version uploaded), with the oracle
     tree, the golden store and the demo data, passes with nothing failed. A source build can
     hide a GPU kernel source missing from the wheel, and only this checks the `gpu` extra's
     resolution from PyPI. After the upload to PyPI the same check runs on an install from PyPI
     alone (`pip install "petakit5d[gpu,test,formats]==1.0.0rcN"`).
9. **The switch (user):** PetaKit5D-GUI and PyPetaKit5D move to `pk5d mcc-shim` / `pk5d-master`
   ([migration.md](migration.md)); the compiled MATLAB package is retired after the first release.
10. **The MATLAB PetaKit5D repository (user):** no pointer in its README for now; whether PetaKit5D
    still takes the 1.8.0 vendoring of cpp-tiff and cpp-zarr and its Windows demos.
11. **The GitHub release:** after TestPyPI and before PyPI (step 8), the release of the tag with its
    notes (below): a pre-release for a candidate, marked Latest for a release.

## Release notes

Every release on GitHub is written in the lab's style for its repositories (the user,
2026-11-30):

- **The tag:** a lightweight tag `vX.Y.Z` on the release commit, once it is `main`'s and `main`'s CI is
  green ("The order of the work").
  The release's title is the tag, and the release is marked Latest.
- **Release candidates** (`vX.Y.ZrcN`, the version scheme above) get the same tag, title and
  notes, as a GitHub pre-release, never marked Latest.
- **The sections:** each a plain word on its own line, only those that apply, in this order:
  New, Performance, Fixes, Behavior change, Build, Docs, Tests.
- **The bullets:** `- ` bullets, one user-facing change each, with measured numbers and their
  setting (threads, CPU type, storage type); no commit hashes or jargon. "Behavior change" lists
  anything that can change results or break use.
- **The last line,** after a blank line:
  `**Full Changelog**: https://github.com/abcucberkeley/PetaKit5D-Python/compare/vPREV...vNEW`,
  where `vPREV` is the tag of the release before (for a candidate, the candidate before, if
  any). The first release, or the first candidate, has no `vPREV`: its last line is
  `**Full Changelog**: https://github.com/abcucberkeley/PetaKit5D-Python/commits/vNEW`.
- **Privacy:** no host, node, mount, storage-vendor or people names. A `~` is written `\~`
  (GitHub's Markdown turns text between tildes into struck-out text); the rendered notes must
  have none: `gh api -X POST markdown -F text=@notes.md -f mode=gfm | grep -c '<del>'` prints 0.
  No AI attribution.
- **The text** is written from the diff `vPREV..HEAD` (for the first release or candidate: the
  package as it is, against MATLAB PetaKit5D) and reviewed before the user's go.

The form:

```
New
- <a new function or option, in a user's words>

Performance
- <what got faster>: <new> s instead of <old> s (<threads>, <CPU type>, <storage type>)

Behavior change
- <what can give other results or break a script, and what to do>

**Full Changelog**: https://github.com/abcucberkeley/PetaKit5D-Python/compare/vPREV...vNEW
```

The release's packages are the wheels that this repository's wheel workflow (`wheels.yml`)
builds for the tag, and nothing else builds them; the workflow's sdist is a build check and is not
published. The wheels are uploaded with twine from a maintainer's machine with the project's API
tokens, to TestPyPI first, then to PyPI after the GitHub release (step 8; the user's decisions of
2026-12-01 and 2026-12-02, the lab's way for its other projects). The wheel workflow publishes
nothing, and no publishing token goes into a CI secret.
