# Platforms: Linux, macOS ARM and Windows

The port's own arithmetic gives the same bits on every supported system. Where it calls the C
library or NumPy (and its LAPACK), the last bits can differ by system: double-precision FFTs on
macOS by up to 5 ulp (pocketfft's twiddle factors from the C library's sine and cosine), point
detection's Anderson-Darling statistics on Windows by up to 8.3e-13 relative (the UCRT's `erf`,
`erfc` and `log`), and, where NaNs of other bits meet in some kernels, the NaNs' bits between
x86-64 and ARM ("Known problems"). This page lists the supported systems, the toolchains, what each system does differently and by
how much, and how the port keeps the results the same. The build flags are in
`docs/decisions/0001-build.md`.

## Supported systems and Python versions

| | Linux x86-64 | macOS ARM (Apple silicon) | Windows x86-64 |
|---|---|---|---|
| system | glibc 2.28 or newer (the manylinux_2_28 wheels of cpp-tiff and cpp-zarr) | macOS 13 or newer (their macosx_13_0_arm64 wheels) | 64-bit Windows 10 or newer (their win_amd64 wheels) |
| CI (GitHub Actions) | ubuntu-24.04: gates every push | macos-15: gates every push (since 2026-12-02; see "macOS" below) | windows-2025: gates every push (since 2026-11-14) |
| also tested on | the reference cluster (glibc 2.28, AVX-512); a runner-like container (glibc 2.39, AVX2) | an M2 Pro Mac, macOS 13.7 | |

- **Python:** 3.11 to 3.14. `requires-python` says 3.11 or newer, but Python 3.15 needs
  h5py wheels for it, which don't exist yet (2026-12-09: NumPy, SciPy, scikit-image and cpp-tiff
  and cpp-zarr 1.9.0 have them; of the extras' packages CuPy and numcodecs have none, and
  Parallel_Imaris_Writer has them since 1.4.0, 2026-12-10), so PetaKit5D-Python does not install
  there from wheels. CI
  tests 3.12, with the pinned environment on Linux (`requirements/linux-x86_64-py312.txt`), and
  3.14 with the newest packages, and on Linux also 3.11 with the newest packages that have it.
  cpp-tiff and cpp-zarr 1.9.0 have wheels for 3.9 to 3.15 and for the free-threaded 3.14t and
  3.15t (Linux and macOS); the port is not tested on free-threaded Python.
- **Not supported:** macOS on Intel processors, Linux on ARM, Windows on ARM and 32-bit systems:
  there are no cpp-tiff and cpp-zarr wheels for them.
- **The GPU paths** (CuPy, CUDA) are tested on Linux only (`docs/decisions/0003-gpu.md`); without
  a usable GPU the CPU paths run. The GPU deconvolution's reads into GPU memory and writes from it
  run on Linux only, as cpp-tiff's and cpp-zarr's GPU paths do; on macOS and Windows its files
  are read and written on the CPU (`docs/guide/gpu_io.md`).

## Toolchains

| | Linux x86-64 | macOS ARM (Apple silicon) | Windows x86-64 |
|---|---|---|---|
| compiler | GCC (reference: 13) | Apple Clang | MinGW-w64's GCC: MinGW-builds' 12.2.0 with the UCRT, the toolchain of the release wheels and of the cpp-zarr and cpp-tiff wheels; MSVC (Visual Studio 2022 or 2026) where a source build doesn't find that toolchain ([decisions/0011](decisions/0011-windows-toolchain.md), below) |
| OpenMP | libgomp: the cpp-zarr wheel's, shared with cpp-zarr and cpp-tiff (`docs/decisions/0008-openmp-runtime.md`) | libomp: Homebrew's (`brew install libomp`), or another found through `OpenMP_ROOT` (a folder with `include/omp.h` and `lib/libomp.dylib`, such as conda-forge's llvm-openmp) | MinGW-w64: the toolchain's `libgomp-1.dll` next to the modules, shared with cpp-zarr and cpp-tiff; MSVC: `/openmp:llvm`, runtime `libomp140.x86_64.dll` next to the modules |
| no contraction | `-ffp-contract=off` | `-ffp-contract=off` | `-ffp-contract=off`; MSVC: `/fp:precise` |
| vector code | GCC vector extensions, AVX2 dispatch | Clang vector extensions (NEON) | GCC vector extensions, AVX2 dispatch; MSVC: the same operations lane by lane |

`petakit5d._ext.core.build_info()` names the compiler, the flags and the OpenMP runtime, and
`fma_contracted()` checks at run time that no multiply-add was fused (tests/test_smoke.py).

**Windows: MinGW-w64's GCC, or MSVC.** The release wheels are built with MinGW-builds' GCC 12.2.0
with the UCRT, the toolchain of the cpp-zarr and cpp-tiff wheels (the user's decision of
2026-11-21, [decisions/0011](decisions/0011-windows-toolchain.md)). It takes the vector paths and
the dispatch, as on Linux, and shares one OpenMP runtime with those libraries; what it needs on
Windows (the x87 unit's precision by thread, its C library's `fma` and `round`, thread_local
objects, pocketfft's pool at exit) is in decisions/0011. CPython, NumPy and SciPy are built with
MSVC, and most Windows machines have Visual Studio and no MinGW-w64, so a source build falls back
to MSVC (below). Every kernel has a path for compilers without GCC's vector extensions and target
attributes: the run-time instruction-set dispatch of the MIP and flat-field kernels runs the
baseline loops, binary morphology and the 3 x 3 x 3 median filter do their compare-exchanges lane
by lane, and pocketfft runs one line at a time. These are the same operations in the same order
(selections, or element-wise IEEE operations), so the bits are the same; only the speed differs.
clang-cl would take the vector paths too; it needs Visual Studio's Clang component, an LLVM
OpenMP runtime to ship and compiler-rt's builtins for `__builtin_cpu_supports`.

### Windows: the toolchain of a source build

`pip install` from source on Windows (and cibuildwheel's builds) takes MinGW-builds' GCC 12.2.0
with the UCRT where it finds it, and MSVC otherwise:

- **Where it looks:** the first `gcc` on `PATH`, and then the folder `tools/get_mingw.sh` unpacks
  the toolchain into when it is given none, `%LOCALAPPDATA%\petakit5d\mingw-12.2.0`
  (`bash tools/get_mingw.sh` fetches it there; Git for Windows' bash has what it needs). The
  toolchain runs from there off `PATH`: its compiler's own programs (cc1, cc1plus, collect2) load
  `libwinpthread-1.dll`, which the archive has in `bin/` alone, so get_mingw.sh puts a copy next
  to them (else they would take the first one on `PATH`, another MinGW-w64's, or fail).
- **What it takes:** a `gcc` with `g++` next to it whose version and runtime are that toolchain's:
  the banner `(x86_64-posix-seh-rev2, Built by MinGW-W64 project) 12.2.0` and the UCRT as its C
  library (`__MSVCRT_VERSION__` 0xE00 in its headers; MinGW-builds' msvcrt builds of 12.2.0 have
  the same banner). Another MinGW-w64 is left out, with its reason: MSYS2's GCC, or the GitHub
  Windows runners' own (MinGW-builds' GCC 15.2.0, also UCRT, in `C:\mingw64\bin` on `PATH`). A
  process loads one `libgomp-1.dll`, the first one asked for, for the modules and the I/O packages
  alike, and another GCC's is not the one the cpp-zarr and cpp-tiff wheels bring. The modules
  import nothing from the libraries' own DLLs (`libcppTiff.dll`, cpp-zarr's), only from these
  runtime DLLs and the system's, so cpp-tiff 1.9.1's `libcppTiff.dll`, which exports 216 names
  where 1.9.0's exported 938, needs no rebuild of them.
- **How:** `pyproject.toml`'s overrides make scikit-build-core's first attempt a Ninja build, in
  which `cmake/Pk5dToolchain.cmake` finds and checks the toolchain before `project()` and fails
  the configure without it; scikit-build-core then builds again (`if.failed`) with its own default
  there, Visual Studio's generator and MSVC. The build log (`pip install -v`) says which toolchain
  was taken and why (`petakit5d: the Windows toolchain: ...`; before it, why MinGW-w64 was not),
  and `petakit5d._ext.core.build_info()` names the compiler.
- **An explicit choice wins:** a toolchain named in the environment (`CC`, `CXX`,
  `CMAKE_GENERATOR`, `CMAKE_ARGS`, `CMAKE_TOOLCHAIN_FILE`) or on CMake's command line
  (`-C cmake.define.CMAKE_CXX_COMPILER=...` with pip), or the switch
  `PETAKIT5D_WINDOWS_TOOLCHAIN`: `mingw` takes MinGW-builds' GCC 12.2.0, found as above, or fails
  with how to get it (the release wheels are built so); `msvc` takes MSVC. A MinGW-w64 named so
  that is not MinGW-builds' 12.2.0 with the UCRT builds, with a warning. In a CMake build tree,
  `-G Ninja -DPK5D_WINDOWS_TOOLCHAIN=mingw` finds and checks the toolchain the same way.

## What differs by system, and what the port does about it

- **Fused multiply-adds.** Clang on ARM contracts `a * b + c` by default; the build turns it
  off everywhere, and refuses flags that turn it back on (`-ffast-math`, `-ffp-contract=fast`,
  `/fp:fast`, ...).
- **The NaN of an invalid operation** (Inf - Inf, 0 * Inf, 0 / 0, Inf / Inf). x86's default
  NaN has the sign bit set (0xFFF8000000000000, single 0xFFC00000); it is MATLAB's NaN. ARM's
  has the sign bit clear (0x7FF8000000000000). A NaN operand keeps its payload, quieted, on
  both. Where such a NaN can reach an output, the port writes x86's: `core.dtypes`' arithmetic,
  and `core.dtypes.x86_nan(r, *operands)` after other NumPy operations (nothing to do on x86).
  Tests: tests/platform/test_nan_rules.py, and the special-value cases of
  tests/platform/test_kernel_hashes.py (`specials.*`). The places, and what is still open, are
  in the table below.
- **Two NaN operands** (NaNs of other bits meeting in a sum: MATLAB's NaN and one with a
  payload, such as NumPy's `np.nan`). Both processors give the first operand's NaN (ARM a
  signalling second one's), but which operand of `a + b` or `a * b` is first is the compiler's
  choice: GCC on x86-64 and Clang on ARM swap them at some sums, so the NaN follows the build,
  not the code. MATLAB gives the first NaN operand as written (measured: the integral image's
  mex and imwarp, 99 inputs where NaNs meet at each sum, single and double). Where the port
  computes MATLAB's NaN there, a value that came out NaN is computed again with each
  operation's NaN made so, `pk5d::x86_nans(r, a, b)` (`cpp/common/pk5d/fpexact.hpp`), as the
  resize kernels' `nan_sum` does; values without NaN keep their arithmetic:
  - the integral image on every system (an input with NaN is computed again): 21 of the 21
    inputs as MATLAB (x86-64's build matched 18 before; ARM's matched them, but swapped sums of
    other inputs);
  - imwarp on ARM (each voxel that comes out NaN): 78 of 78. On x86-64 imwarp computes no voxel
    again, 29 of the 78 (32 before the cubic code of 2026-11-19: the compiler's choices follow
    the code); the recomputation there cost 5 to 10% of cubic's speed when it was measured
    (Known problems);
  - the linear filters on ARM (each output value that comes out NaN), with
    `pk5d::x86_fma_nans(r, a, b, c)` for the fused taps. MATLAB's filters take a tap's NaN
    before the running sum's: a fused tap's factors, a plain tap's product, a chain of a padded
    column before the chains above it (measured: convn, imfilter along each axis with each
    padding and on its sparse path, imgaussfilt3, single and double; NaNs of three kinds and
    infinities meeting). x86's fused multiply-adds give that too, in every form (132, 213, 231),
    and keep the addend's NaN at 0 * Inf + NaN; ARM's take the addend's first and give their own
    default NaN at 0 * Inf + NaN (measured: the cluster's Xeon Gold 6146, the M2 Pro). ARM's
    filters now give MATLAB's bits in these outputs (before: 12 to 591 NaNs differed per output)
    but where x86-64's differ too: 12 NaNs of the zero-padded double column pass, whose last
    rows' tap order is not MATLAB's (parity row N5). On x86-64 the filters keep their code: the
    fused chains and the vector loops' plain sums give MATLAB's bits, the one-value path's plain
    sums the compiler's choice (GCC: 13 of 159 NaNs of imfilter's sparse path along x differ
    from MATLAB);
  - the deskew kernels in every build without the mex's AVX2 code (ARM, and `deskew_scalar` on
    x86-64), each float value that comes out NaN: the first NaN operand of the mex's formula as
    written. Against the three mex files (NaNs of three kinds and infinities meeting): the same
    bits in the interpolation to a step size and in every row of the warp's and the fused
    kernel's lines but the mex's scalar tail (the rows past floor(len / 8) * 8), where the mex
    binary takes other operands (76 and 54 of about 12,000 NaNs of the warp, 535 and 554 of
    about 41,500 of the fused kernel, forward and reverse). The AVX2 build keeps the mex's code:
    the compiler's choice, in every row (341 and 424 NaNs of the warp, 552 and 544 of the
    interpolation, 3,531 and 3,408 of the fused kernel differ from the mex).
  - convn and conv2 of a kernel with Inf or NaN (and of an image with them where a kernel
    larger than the image swaps the roles) on every system: every operation's NaN written out
    (`taps_nd_inside`), a product's the image value's before the tap's, a sum's the product's
    (a fused tap's factors') before the running sum's. MATLAB gives these in every probe output
    (NaNs of three kinds and infinities meeting, plain and fused sums, single and double), but
    where its small arrays' sums differ from the port's (Known problems).
  - the point detection's separable filter (`detect.conv3fast`) on ARM, each value that comes
    out NaN: the sums' operands in the order GCC 13's x86-64 build takes them (measured: along x
    as written; along y and z the later voxel before the earlier one and the tap's product before
    the running sum), so that ARM gives the reference platform's bits (Apple Clang took the sums
    along y as written). MATLAB's order is not known (a mex without source). x86-64 keeps the
    compiler's choice: the Windows builds gave GCC's bits in the y pass on the case's form before
    2026-12-01 (the payload NaN meeting MATLAB's), and on Linux's GCC builds
    tests/platform/test_nan_rules.py checks that GCC still takes that order (a drift check).

  Tests: tests/platform/test_nan_rules.py (a reference of the integral image's passes in
  `core.dtypes`' arithmetic; imwarp's and the deskew kernels' NaNs side by side, on the builds
  that compute the rule; references of the filters' tap programs and tap correlations, the
  fused ones on x86-64 too; conv3fast's NaNs that meet, against a reference of that order, on
  ARM), `specials.meeting_nans` and `specials.conv_overlap`.
  **The pinned cases keep NaNs of other bits apart** (no output sees two, except where the
  kernel fixes their order itself: the ordered sums, reduce, the integral image, convn and conv2
  of kernels with Inf or NaN), since a sum's NaN is otherwise the compiler's choice, which
  another build can change (the stable-ABI build did for imwarp cubic): kernels with a footprint
  take the payload NaN on an input of its own (`payload_only`) or out of the other NaNs' reach.

| Where | Invalid operation | MATLAB's result has it when | Status |
|---|---|---|---|
| `core.dtypes` plus, minus, times, rdivide, ldivide | all | the operands hold Inf or 0 | x86's NaN |
| sums (`kernels.ops`, C++ `ops_sum`; reduce's own NaN rule) | Inf + -Inf | the data hold both infinities | x86's NaN |
| decon's acceleration sums (C++ `decon/accel.cpp`) | Inf + -Inf | the iterates hold both infinities | x86's NaN |
| `params.literal` (MATLAB's text values) | `Inf-Inf`, `Inf*0` | the text says so | x86's NaN |
| `matlabcompat.stats.prctile` | Inf - Inf in the interpolation | -Inf and Inf are neighbours | x86's NaN |
| `matlabcompat.neighbors` sph2cart | Inf * 0 | an Inf radius at a zero sine or cosine | x86's NaN |
| `stitch.geometry` batch grid | 0 / 0 | a stitched size with a zero | x86's NaN |
| `kernels.stitch` feather blending, MATLAB's code | 0 / 0, Inf * 0, Inf - Inf | a voxel without weight; Inf data or weights | x86's NaN |
| tile blending (C++ `stitch/tile_blending.cpp`: 'none', and the last step `nv .* (1 - z) + nvf .* z`) | Inf * 0 | the tiles hold Inf | x86's NaN |
| feather blending (C++ `stitch/feather_blending.cpp`) | Inf * 0, Inf / Inf | Inf weights | x86's NaN |
| flat-field correction (C++ `flatfield/kernels.inc`, and its NumPy reference) | Inf - Inf | Inf in the data and the background | x86's NaN |
| scale and offset (C++ `core/ops/ops_convert.cpp`) | Inf * 0, Inf - Inf | Inf data with a zero scale or an infinite offset | x86's NaN |
| the deskew/rotate warp and the skewed space interpolation (C++ `deskew`, both layouts: without AVX2 a float value that comes out NaN computed again with `pk5d::x86_nans`, `deskew/nans_x86.hpp`) | Inf * 0, Inf - Inf, and NaNs that meet | float data with Inf (Inf * 0 at whole coordinates and zero interpolation weights) or NaN | x86's NaN (`specials.deskew_infinities`, tests/platform/test_nan_rules.py); where NaNs of other bits meet, without AVX2 (ARM, `deskew_scalar`) the mex's formula as written, the mex's bits but in its scalar tails (measured), and in the AVX2 build the compiler's choice |
| `matlabcompat.resize` (imresize, imresize3: C++ `resize`, a NaN sum computed again by `nan_sum`) | Inf * 0, Inf - Inf | float data with Inf | x86's NaN (measured on ARM with many infinities, and `specials.warp_and_resize`) |
| `matlabcompat.filters` (convn, conv2, imfilter, imgaussfilt: the multiply-add chains of C++ `filters`; on ARM an output that comes out NaN computed again with `pk5d::x86_fma_nans` and `pk5d::x86_nans`) | Inf * 0, Inf - Inf, and NaNs that meet | float data with Inf and a zero tap, or both infinities in a window, or NaN | x86's NaN (`specials.filters_infinities`, tests/platform/test_nan_rules.py); where NaNs of other bits meet, MATLAB's (a tap's NaN before the running sum's, measured) on ARM, and on x86-64 too but in the one-value plain sums (the compiler's choice); with MSVC's C runtime's `fma` where NaNs meet not measured |
| convn and conv2 of a kernel with Inf or NaN (C++ `filters`' `taps_nd_inside`: MATLAB's sums cover the overlap of the two arrays only, so the taps that would read the zero padding are left out; each operation's NaN written out on every system) | Inf * 0 with the padding (none: left out), Inf * 0 and Inf - Inf in the overlap, and NaNs that meet | a kernel (or, for a kernel larger than the image, an image) with Inf or NaN | MATLAB's values and NaN (measured): a product's NaN the image value's before the tap's, then the product's before the running sum's, x86's default NaN for an invalid operation (`specials.conv_overlap`; oracle cases `conv2.nonfinite.*`, `convn.nonfinite.*`); but where MATLAB's small-array sums differ (Known problems) |
| `matlabcompat.warp.imwarp`, linear and cubic (C++ `warp`: on ARM a voxel that comes out NaN computed again with `pk5d::x86_nans`) | Inf * 0, Inf - Inf, and NaNs that meet | float data with Inf (linear: at a whole coordinate, the second sample's weight 0) or NaN; cubic: double data whose sums pass the largest double (MATLAB's sums take twice Keys' weights and the 1/8 only at the end, so a sum overflows where Keys' would pass a half, a quarter or an eighth of it, along x, y and z: Inf, and NaN where infinities of both signs meet) | x86's NaN (`specials.warp_cubic`, `specials.warp_and_resize`, `specials.infinities`; oracle cases `cubic_extreme_*`); where NaNs of other bits meet, MATLAB's on ARM and the compiler's on x86-64 (tests/platform/test_nan_rules.py, on ARM) |
| integral image (C++ `stitch/integral_image.cpp`: `PK5D_X86_NAN`; an input with NaN computed again with `pk5d::x86_nans`) | Inf - Inf, and NaNs that meet | single tiles with both infinities, or NaN | x86's NaN, the first NaN operand as written (`specials.integral_image`, `specials.meeting_nans`, `specials.infinities`) |
| the resize kernels' fdlibm pow and cubic kernel (C++ `resize`: `PK5D_X86_NAN`) | 0 / 0, Inf - Inf, Inf * 0 | pow: a negative base with a fractional exponent, (+-1)^(+-Inf); the kernel: \|x\|^3 overflows. Never: the cubic weights take \|x\|^3 of distances of at most 2 | x86's NaN (`specials.resize_pow`, `specials.infinities`) |
| the stitching distance maps (`stitch.distance`, the products with the box weights) | Inf * 0 | a negative weight degree (the weights' floor is Inf in single) | x86's NaN (tests/platform/test_nan_rules.py; found on ARM by tests/stitch/test_distance.py `slab.wd-1`) |
| the stitching registration's shift and peak (`stitch.registration`) | 0 / 0 | the slabs that see an axis weigh 0 | x86's NaN (tests/platform/test_nan_rules.py; found on ARM by tests/stitch/test_registration.py `weights.nan.3`, `.6`) |
| the point detection's local maxima (`detect.locmax3d`, C++ `detection`: `PK5D_X86_NAN`) | Inf * 0 | +-Inf that is no maximum (-Inf, or +Inf beside another +Inf) | x86's NaN (`detection.locmax3d`, tests/platform/test_nan_rules.py) |
| the point detection's voxel statistics (`detect`'s pre-fit: C++ `detection`'s `prefit_stats`; on ARM an output that is NaN where no input and no scalar it takes is gets x86's NaN) | Inf - Inf, 0 / 0 | infinite window sums; a zero window (T and df) | x86's NaN; an input's NaN passes with its bits (`detection.prefit_stats`, tests/platform/test_nan_rules.py); on ARM a made NaN stays ARM's in an output that also takes a NaN scalar (A, c and sres take gsum, g2sum, n and gfac; T and df also C11, kLevel and the SE's factor) or where it meets an input's NaN (on x86 the compiler's choice there) |
| the point detection's separable filter (`detect.conv3fast`, C++ `detection`: on ARM a value that comes out NaN computed again with `pk5d::x86_nans`) | Inf * 0, Inf - Inf, and NaNs that meet | data with both infinities within a kernel's reach, or Inf at a zero tap; NaN | x86's NaN (`detection.conv3fast`, tests/platform/test_nan_rules.py); where NaNs of other bits meet, GCC 13's order on ARM (above), the compiler's on x86-64 |
| the point detection's mex fits' covariance (C++ `detection/mexfit.hpp`, `covariance()`) | 0 * Inf, then negated | a fit whose Jacobian is singular at its result (a zero on R's diagonal; not measured in MATLAB) | NaNs of both signs, which meet in sums: the compiler's choice on every system (Known problems) |
| decon's ratio `x ./ max(v, eps)`, FFTs of data with Inf | Inf / Inf, Inf * 0, Inf - Inf | the data hold Inf | FFT outputs: recorded (`specials.fft_and_decon`), see the FFT section |

  Real microscope data (uint16) hold no Inf or NaN, so outside the feather blending of
  MATLAB's code these NaNs come from special values in float inputs. In C++ the step is
  `PK5D_X86_NAN(r, a, b)` (`cpp/common/pk5d/fpexact.hpp`), which expands to `r` except on ARM,
  so the x86-64 builds compile the same code (checked by disassembly). The recomputations of the
  filters (ARM only) and of the deskew kernels (builds without AVX2) are left out of the x86-64
  builds the same way: their modules disassemble as before. No hardware mode gives a negative
  default NaN: AArch64's FPCR.DN gives the positive one and drops payloads. The
  `specials.*_infinities` cases hold many infinities (`infinities` in
  tests/platform/_kernel_cases.py, a tenth of the values): with one infinity of each sign, as in
  the other `specials.*` cases, an interpolation or filter makes no invalid operation unless a
  zero weight or the other infinity happens to be in reach.
- **64-bit integers to single.** AArch64 compilers convert vectors of int64 to float through
  double, which rounds twice above 2^53 (2^53 + 2^29 + 1 became 2^53, not 2^53 + 2^30). The
  port's cast (`kernels.ops.convert(x, 'single', mode='cast')`) rounds once on every processor
  (`pk5d::int64_to_float`); MATLAB's `single()` rounds through double on purpose and still
  does. NumPy's `astype(np.float32)` of int64 rounds twice on ARM too: don't use it where MATLAB
  rounds once. Tests: tests/platform/test_conversions.py.
- **MSVC's selects.** MSVC (19.5x, also with `/fp:strict`) compiles `a >= b ? a : b` and
  `a <= b ? a : b` to `maxss`/`minss`, which return b on a tie: `max(-0, 0)` gave +0 where
  MATLAB keeps -0 (decon's acceleration step, the flat-field correction, the clamps of
  `kernels.ops`). `PK5D_GE_SELECT` and `PK5D_LE_SELECT` make the select on the bits under MSVC
  and are the plain expressions elsewhere.
- **Line ends.** git on Windows checks text files out with CRLF by default (core.autocrlf), which
  changed the bytes of the MATLAB helper and harness files that oracle keys hash.
  `.gitattributes` (`* -text`) checks every file out as committed. Text files that tests
  or the port write must be written with `newline="\n"` (Python's text mode writes CRLF on
  Windows); the oracle cases' input generators do. cpp-zarr writes `.zarray` and the other zarr
  metadata in text mode, so with CRLF on Windows: MATLAB reads them the same, and the oracle
  keys and comparisons take zarr metadata with LF line ends (`testing.cases.tree_hash`,
  `testing.compare`).
- **MATLAB's parameter files on Windows.** `writeJsonFile` writes the JSON with
  `fprintf(fid, s)`, which turns the `\\` of a Windows path into `\`, so `parameters.json`
  is not valid JSON where a parameter holds a Windows path; the port writes the same bytes.
- **Tests that need POSIX tools** (the fake Slurm, the fake rsync, bash tasks) skip on Windows.
- **Task runners** (`jobs.single`'s pools) run on Linux only; elsewhere every single job runs
  its own task.
- **OpenMP version.** MSVC's `/openmp:llvm` has OpenMP 3.1's features but reports `_OPENMP`
  200203 (2.0); MinGW-w64's GCC 12.2 reports 201511 (4.5).
- **The C library's elementary functions** (exp, log, sin, pow, hypot) differ in the last bit
  between glibc versions, Apple's libm and the UCRT. Where MATLAB's bits matter the port uses
  its own fdlibm-based functions (`petakit5d.matlabcompat.elementary`), not libm or NumPy's
  transcendental ufuncs. The FFTs' twiddle factors are the exception (next section).
- **The C runtime's `ldexp` below the normal range.** Windows 10's C runtime (`ucrtbase.dll`
  10.0.19041) truncates `ldexp` results that are subnormal instead of rounding them to nearest
  (measured 2026-11-19: 8,618 of 19,018 random values with a subnormal result one unit low in
  magnitude; `ldexp(1.5, -1074)` gives one unit where ties to even give two). glibc rounds them,
  and so, as far as the oracle cases show, do Apple's libm and Windows Server 2025's C runtime.
  NumPy's `ldexp` calls the C runtime's where it has no AVX-512 loop (as on AVX2 processors),
  and Python 3.12's `math.ldexp` truncates there too. fdlibm's pow ends with `scalbn` for
  subnormal results, which `matlabcompat.power` took from `np.ldexp`, so five oracle cases with
  such results differed from MATLAB on Windows 10 (they pass on the Mac and on GitHub's
  runners). The port no longer depends on it: `power` rounds them in one IEEE operation between
  exact steps, which gives the same bits everywhere: for one pair as fdlibm's `scalbn` does (the
  exponent plus 54 written into the bits, then a multiplication by 2^-54), for arrays with an
  addition (the value in units of 2^-1074, exact, plus 2^52), which keeps subnormal operations
  out of the vector code (a vector multiplication with subnormal results takes microcode
  assists on Intel processors, about 40 times as long per value). The resize kernels' C++ pow
  takes fdlibm's form (`std::ldexp` before). Other code of the port takes no result that can be
  subnormal and inexact from `ldexp` or `scalbn` (`core.dtypes.eps` makes powers of two, which
  are exact, `testing.synth`'s exp stays above 2^-1000, and fdlibm's exp and hypot
  (`matlabcompat.elementary`; the C++ hypot of decon and of single `abs`) multiply by a power of
  two themselves), but for one: the detection fits' correctly rounded exp (C++
  `detection/mexfit.hpp`) scales its subnormal results with `std::ldexp`, and the MSVC build on
  Windows 10 gave 183 of the 6,350 values of the pinned case `detection.cr_exp` one unit low
  (measured 2026-11-21). The MinGW-w64 build takes MinGW-w64's `ldexp` (the x87 unit's `fscale`,
  rounded once), which rounds them, as does Windows Server 2025's C runtime. Tests:
  tests/matlabcompat/test_elementary.py (the scaling against exact rational arithmetic, and
  power, with its oracle cases, under an `ldexp` that truncates as Windows 10's does) and
  tests/matlabcompat/test_resize.py (the C++ pow's subnormal results).
- **NumPy's SIMD dispatch and OpenBLAS's kernels** depend on the CPU (AVX-512, AVX2, NEON). The
  port's sums that feed outputs run in a fixed order in its own kernels. Dense LAPACK is used
  in one place, the null spaces of `matlabcompat.lsq` (next section).
- **File systems.** Windows and macOS are case-insensitive by default; the few tests that need
  names differing only in case, or symbolic links, skip there. Windows limits paths to 260
  characters unless long paths are enabled, as on GitHub's runners (install guide, "Windows:
  long paths").
- **Path separators** (parity row F10, approved 2026-12-02). The port uses `/` in the paths it
  builds, stores, writes or returns, on every system, so a file written on Windows (a
  `timepoints.txt`, a parameter file, a job log) has the same paths as on Linux and macOS.
  Windows and Python accept `/` (a UNC path as `//server/share/...`), and the port's own
  folder code (`mkdir_recursive`) walks such a path from its drive or share. Paths given to the port keep
  working with either separator; Linux and macOS are unchanged (`\` is an ordinary character in
  their file names and is left alone). MATLAB on Windows gives `\` from `fullfile`, `dir` and
  `pwd`, and Parallel_Imaris_Writer's file finder joined a folder and a name with `\` before
  1.3.0 (1.3.0 and later, 1.5.0 the `imaris` extra's floor among them, give `/`, except in a
  folder that starts with `\\?\` or `\\.\`); the port writes `/` there.
  - **Where it applies.** A path parameter (by its MATLAB name: names ending in `Path`,
    `Paths`, `Dir`, `DirName`, `DirStr`, `Fullpath`, `Fullname`, `Filename`, `File`, `Fn`,
    `Folder` and their plurals, and a few others such as the flat-field and PSF images) reaches
    the function with `/` from all three ways in (Python, MATLAB names, the command line).
    `processFunPath` holds function files or function texts (MATLAB code, an import path, a
    JSON record): only its texts that end in `.mat` or `.txt` are taken as paths.
    `core.paths.slash_path` and `join_path` give `/` where the port builds paths, and
    `fileparts`, `matlab_dir`, `dir_recursive` and `simplify_path` give their folders with
    `/` (`filesep` is `/`). The job framework takes its input and output paths, `jobLogDir`
    and `tmpDir` with `/`, and a movie of point detection read from a MATLAB file gets its
    paths with `/`, as do the tile lists and the per-block and distance-map files of stitch
    and block information files read back (also ones MATLAB wrote on Windows). So the
    parameter files, job records, logs, stitch and block information,
    `timepoints.txt` and the results the functions return have `/`.
  - **Long paths and device paths.** The long-path prefix is dropped: `\\?\C:\data` is
    taken as `C:/data` and `\\?\UNC\server\share\data` as `//server/share/data` (Python is
    long-path aware; paths past 260 characters need Windows' long-path setting, install guide).
    A device path (`\\.\...`, `\\?\Volume{...}\...`) is left as given: after its prefix `/` is
    no separator (and NTFS refuses it in a name), so such paths are not supported as dataset
    folders.
  - **Kept native.** The arguments of Python tasks and the function strings that show them stay
    as given (the port's own paths in them already have `/`). A bash task (text
    the user gives) runs through `cmd.exe` on Windows as given. The package's own folders on
    `sys.path`, its DLL folders and the cluster's cgroup files are used as the system gives
    them; they are not written anywhere.
  - **Differences from MATLAB.** On Windows MATLAB's `fileparts`, `dir` and `fullfile` give
    `\`, and the port `/` (`'C:\data\a.tif'` has the folder `'C:/data'`). Linux and macOS are
    as before, MATLAB's own replacements included: the job metrics' `strrep(..., '\', '/')`
    and SIM's automatic processing's `replace(dataPaths, '\', '/')` and `replace(PSFs, '\',
    '/')`, on every system.

## Measured: the kernels' bits on each system

tests/platform/test_kernel_hashes.py runs every kernel on fixed inputs and compares the digest
of its outputs with the one recorded on Linux x86-64 (`kernel_hashes.json`). The inputs come
from exact arithmetic (the counter-based generator of `testing.synth`, literals) and hold the
special values (MATLAB's NaN, a NaN with a payload, both infinities, -0, subnormals, the largest
values) where the kernels take float data; volumes are never cubic and long enough for the
vector loops, their tails and the fixed-order sums' blocks. The cases reach every binding of
the extension modules and every function of `matlabcompat` (two tests check that by recording
the calls), so a new kernel needs a case. A digest that differs fails its case by name;
`python tests/platform/_kernel_cases.py --save out.npz` on both systems and `--compare a.npz
b.npz` measure the difference.

| System | Pinned cases (non-FFT kernels) | Result |
|---|---|---|
| Linux x86-64: the cluster (Xeon Gold 6146, AVX-512, glibc 2.28, GCC 13.2), Python 3.12 | 65 | the pins (made there) |
| Linux x86-64: runner-like container (Ubuntu 24.04, glibc 2.39, GCC 13.3, AVX2), Python 3.12 and 3.14 | 65 | the same bits |
| macOS ARM (M2 Pro, macOS 13.7, Apple Clang 14, libomp 23), Python 3.12 and 3.14 | 45 | the same bits (before the filters' and the deskew kernels' NaN fix the 2 `specials.*_infinities` cases differed in NaN signs only); `specials.conv_overlap`, `specials.warp_cubic` since its sums are MATLAB's, point detection's cases (`detection.*`, `neighbors.rangesearch`, `signal.*`), `interp.*`, `correlation.*` and `elementary.power_subnormal`, not measured yet |
| macOS ARM (GitHub's macos-15, 3 CPUs, Apple Clang), the cpp-tiff and cpp-zarr 1.8.0 wheels, Python 3.12 and 3.14 | 68 | 64 the same bits; `detection.conv3fast`, `detection.fit_mex.fits`, `detection.locmax3d` and `detection.prefit_stats` differed in NaN bits only (the CI of 2026-12-01; their fix: see "macOS: cpp-tiff and cpp-zarr 1.7.3 and 1.8") |
| Windows x86-64 (GitHub's windows-2025, MSVC), Python 3.12 and 3.14 | 45 | the same bits (the CI, measured 2026-11-19: see "How Windows is tested"); `specials.conv_overlap`, `specials.warp_cubic` since its sums are MATLAB's, point detection's cases (`detection.*`, `neighbors.rangesearch`, `signal.*`), `interp.*`, `correlation.*` and `elementary.power_subnormal`, not measured yet |
| Windows x86-64 (GitHub's windows-2025), MinGW-w64's GCC 12.2 and MSVC, Python 3.12 and 3.14 | 65 | the same bits with both toolchains (the CI of 2026-11-21: all 77 tests of test_kernel_hashes.py passed in each job) |
| Windows x86-64 (GitHub's windows-2025, AMD EPYC), MinGW-w64's GCC 12.2 with the UCRT's `erf`, `erfc` and `log` in the Anderson-Darling statistics, and MSVC, Python 3.12 and 3.14 | 68 | the same bits with both toolchains; of the 9 recorded cases, 6 give Linux's bits with MinGW-w64 (5 with Python 3.14: `lsq.lsqlin`, NumPy's LAPACK), 2 with MSVC (1); the two Anderson-Darling cases give the same bits with both toolchains (measured 2026-11-21) |
| Windows x86-64 with MinGW-w64's GCC 12.2 (a Windows 10 22H2 machine, Xeon Gold 6442Y, AVX-512), Python 3.12 (abi3 wheel) and 3.11 | 65 | the same bits; of the 9 recorded cases, 6 give Linux's bits too (the table below); measured 2026-11-21 | |
| Windows x86-64 with MSVC, the same machine and wheel workflow run | 65 | the same bits but `detection.cr_exp` (Windows 10's `ldexp`, see "What differs by system"); of the 9 recorded cases, 2 |

On that Windows 10 machine, all 74 cases of `tests/platform/_kernel_cases.py` (pinned and
recorded) against Linux's (Rocky 8, glibc 2.28), with both toolchains' wheels of one commit: 71 give
Linux's bits with MinGW-w64, 66 with MSVC. The others (ulp: a unit in the last place of the
output's largest value; relative: of the value itself; the Anderson-Darling rows' MinGW-w64
column is from before its statistics took the UCRT's functions, 2026-11-21, since when they give
MSVC's bits, as on the runners):

| Case | MinGW-w64 | MSVC |
|---|---|---|
| `fft.matlab_fft`, `fft.half_spectra`, `xcorr.ncc` | the same bits | the double outputs: 60 to 87% of their values, by at most 5 ulp |
| `specials.fft_and_decon` | the same bits | two outputs: 2,246 and 2,382 NaNs of the other sign, and 2 values each by 1 or 2 units in their own last place |
| `detection.cr_exp` (pinned) | the same bits | 183 of 6,350 values (subnormal), one unit low: Windows 10's `ldexp`, above |
| `filters.edgetaper` | the double output: 13% of its values, 1 ulp | 32%, 1 ulp |
| `detection.ad_stat` (the C library's `erfc` and `log`) | libmingwex's: 3 of its 50 outputs, one value each, relative 2.1e-13 at most | 10 outputs, 17 values, 3.4e-13 |
| `detection.fit_mex.ad` (`erf` and `log`) | libmingwex's: 2 of its 8 outputs, 3 values, 5.9e-14 | 4 outputs, 42 values, 8.3e-13 |

edgetaper's differences with MinGW-w64 come from NumPy, whose `np.fft` and complex `np.abs` it
calls (NumPy's Windows wheels are MSVC builds); its half spectra, the port's, give Linux's bits.
The MinGW-w64 build computes long double in 80 bits, as GCC does on Linux, so that pocketfft's
twiddle factors start from Linux's angles (MSVC's long double is double, as on ARM), and
MinGW-w64's x87 functions, run at 64 bits ([decisions/0011](decisions/0011-windows-toolchain.md)),
agree with glibc's more often than the UCRT's (of 20,000 random arguments, exp: 18 differ from
glibc's, the UCRT's 93; sin 45 and 485; cos 10 and 867; erfc 905 and 8,768). The Anderson-Darling
statistics take the UCRT's `erf`, `erfc` and `log` all the same, for their speed (the user,
2026-11-21; [decisions/0011](decisions/0011-windows-toolchain.md)).

The cases whose digests are recorded, not pinned, and how much they differ (largest difference
in ulps of the largest |value| of the output; FFT outputs in single precision included):

| Case | What it holds | Linux glibc 2.28 against 2.39 | Linux against macOS ARM |
|---|---|---|---|
| `fft.matlab_fft` | fft, ifft, fftn, ifftn | the same bits | single: the same bits; double: 35 to 85% of the values, by at most 4 ulp (4.7e-16 of the largest) |
| `fft.half_spectra` | half spectra of FFT convolutions, OTFs | the same bits | single: the same bits; double: 73 to 87%, at most 5 ulp (6.0e-16) |
| `filters.edgetaper` | edgetaper | the same bits | single: the same bits; double: 43%, at most 2 ulp (2.5e-16) |
| `decon.otf_and_rl` | decon's OTF, RL and OMW steps (single) | the same bits | the same bits |
| `xcorr.ncc` | the registration's NCC | the same bits | single: the same bits; double: 81%, at most 1.5 ulp (2.8e-16) |
| `specials.fft_and_decon` | FFTs and an RL step of data with Inf and NaN | the same bits | the single FFT and the RL step: the same bits; the double fftn: NaN signs (Inf - Inf's are ARM's; the FFT negates the payload NaN and adds it to itself, so its sign follows the build), finite values by at most 1 ulp |
| `detection.ad_stat` | the Anderson-Darling statistic of point detection's fits (`adtest_mex`'s, with the C library's `erfc` and `log`, as MATLAB's mex) | the same bits | not measured yet |
| `detection.fit_mex.ad` | the A^2 of the fitGaussian3D mex's residuals and its test (the C library's `erf` and `log`, as MATLAB's mex) | not measured yet | not measured yet |
| `lsq.lsqlin` | lsqlin and the assignment's exact optimum (dense SVD) | 4 of 6 values, by at most 1.5 ulp (1.8e-16); the bounded assignment 2 of 6, 0.5 ulp | 3 of 6 values, 1 ulp (1.2e-16); the bounded assignment: the same bits |

- **Why FFTs differ:** pocketfft (the default backend) computes its twiddle factors with the C
  library's `cos` and `sin` (in double, for single and double data), from an angle computed in
  `long double` (80 bits on x86-64, 64 on ARM and with MSVC). Single-precision transforms round
  those factors to float, so their last-bit differences almost never show; double-precision ones
  keep them. glibc 2.28 and 2.39 gave the same factors for these lengths; Apple's libm did not.
  FFTW (the exact backend's libraries) takes its factors from the C library as well
  (`testing.fft_reference`: glibc 2.28 and 2.35 differ from 2.39 at 944 arguments up to 2048).
  The decon outputs, single precision throughout, have the same bits on the systems measured.
- **Why lsqlin differs:** the exact optimum of `matlabcompat.lsq` (with equality rows, or when
  the least squares break a bound) takes null spaces by NumPy's dense SVD, so its last bits
  follow the LAPACK and BLAS of NumPy's build and their kernels for the CPU: OpenBLAS's Haswell
  and SkylakeX kernels already differ, and macOS 13 takes NumPy's OpenBLAS wheel (NEON kernels;
  macOS 14 and newer take its Accelerate wheel). The stitching shifts are rounded
  from these values, and the ones within 1e-12 of a rounding boundary are flagged
  (`near_round_boundary`). The assignment whose bounds hold (sparse LU and sparse products only)
  is pinned (`lsq.assignment`).
- **The tolerance** for FFT-based outputs on macOS ARM and Windows against Linux is that of the
  permissive backend against MATLAB (`docs/decisions/0006-fft-backends.md`); the measured
  differences above are far inside it.

## macOS: cpp-tiff and cpp-zarr 1.7.3 and 1.8

- **With the 1.7.3 wheels** (the port's requirement until 2026-12-01), whichever of cpp-tiff and
  cpp-zarr is imported second crashes (segmentation fault) on its first write: both wheels export
  the same weak C++ template code, and macOS merges such symbols across loaded modules (Linux
  loads modules with RTLD_LOCAL; Windows does not merge). CI's macOS jobs therefore run the
  tests in pytest-xdist workers (`-n 3 --max-worker-restart=2000`), so that a crash ends only its
  worker: with 1.7.3 about 1,100 tests crashed, each restart cost about 8.5 s, and the step took
  from 30 minutes to more than its 110-minute limit, so its results were incomplete and varied
  from run to run. Those jobs reported without gating.
- **With pre-release builds of 1.8.0** (2026-11-18 and 19; the releases are later commits,
  cpp-tiff's of 11-29 and cpp-zarr's of 12-01, which adds the output mappings and the fork
  change; the libraries export only their module init and hide their C++ runtime), the crash
  is gone: both import orders
  write and read back in fresh processes, and the whole CPU suite runs in one process, without
  workers, in about 13 minutes on an M2 Pro (Python 3.12 and 3.14). Its results on test's head
  of 2026-11-19 (25,363 passed, 1,225 failed, 4,988 skipped):
  - 1,221 failures are those of the same suite on Linux with the 1.8.0 wheels, so they come with
    1.8.0, not with macOS: cpp-tiff 1.8.0 writes other bytes than 1.7.3 (the tests' input files,
    so 1,016 oracle cases get new keys; the port's tiff outputs, so about 180 cases see MATLAB's
    voxels in other bytes), and 12 binding tests expect 1.7.3's messages and gaps (10 strict
    xfails of gaps that 1.8.0 fixes now pass). Since the oracle keys take tiff and zarr inputs by
    their decoded content, output tiffs are compared by voxels and tags and the binding tests
    follow the installed version, all but 8 of them pass with the 1.8.0 wheels on Linux. The 8
    are cases whose MATLAB functions report the input files' sizes in bytes, which 1.8.0 changes
    by a few bytes; their inputs became uncompressed tiffs that the tests write byte for byte, and
    the whole suite passes with the published 1.8.0 wheels on Linux (2026-12-01).
  - 4 failed on macOS only, and pass or skip now: the NaN signs of the stitching distance maps
    and the registration (3 cases; their table rows above), and tests/jobs/test_single.py's
    `test_call_ends_its_pools_and_folders`, which expects a task runner's folder (Linux only)
    and skips elsewhere.
- **A process's first zarr read with several threads can crash on Apple silicon with cpp-zarr below
  1.10.0** (found 2026-12-23): its blosc2 marks its unshuffle function as chosen before every thread
  can see it. On an M2 Pro 39 of 29,976 new processes crashed that read a good array with 8 threads,
  5 of 33,238 with 2, and none of 30,177 that read a small one with one thread first. `petakit5d.io`
  therefore makes, reads and removes a small array in the temporary folder before a process's first
  read or write there (without room for it, the first call has one thread). A program that calls
  cpp-zarr itself needs the same. The Imaris conversion of zarr arrays reads them with
  Parallel_Imaris_Writer's own copy of cpp-zarr, which this doesn't cover.
- **With the published 1.8.0 wheels** (the port's requirement since 2026-12-01; the CI's
  macos-15 runners, 3 CPUs, still in workers): no worker crashed, and 4 tests failed in every
  job, Python 3.12 and 3.14: test_kernel_hashes.py's pinned bits of `detection.conv3fast`,
  `detection.fit_mex.fits`, `detection.locmax3d` and `detection.prefit_stats`, cases added on
  2026-11-20 that had not run on macOS before (the M2 Pro's results above are older). They
  differed in NaN bits only, every other value, Inf and NaN position being Linux's: Linux gave
  each of the four macOS digests once its NaNs were rewritten as ARM makes them. ARM's default
  NaN came from locmax3d's Inf * 0, prefit_stats' Inf - Inf and 0 / 0, conv3fast's Inf - Inf and
  the mex fits' covariance's 0 * Inf (negated in the next step, so every NaN there had the other
  sign; Known problems); and where NaNs of other bits meet, conv3fast's sums along y took the
  other operand (Apple Clang's order is the code's, GCC 13's swapped). The three kernels now
  write x86's NaN on ARM, conv3fast in GCC's order; the case of conv3fast keeps the payload NaN
  on a volume of its own, and that of the mex fits pins the covariance's NaNs as one NaN. The
  thread count is not a cause (Linux gives the pins at 1, 3 and 4 threads). In a trial run of
  the fix (2026-12-01) the four cases and the new NaN tests passed on macos-15, Python 3.12 and
  3.14.
- **The macOS jobs gate since 2026-12-02**, after the fix passed in three trial runs and in dev's
  run, Python 3.12 and 3.14. They still run the tests in workers.

## How Windows is tested

- **On GitHub's runners only:** windows-2025, Python 3.12 and 3.14, the port built from source
  as `pip install` builds it (`.[test,figures,n5]`), and the whole CPU suite
  (`pytest -v --timeout=900`), on every push; the jobs gate since 2026-11-14 (after two green
  runs in a row). Each Python has both of a source build's paths (above, "Windows: the toolchain
  of a source build"; [decisions/0011](decisions/0011-windows-toolchain.md)): with MinGW-builds'
  GCC 12.2.0, which `tools/get_mingw.sh` put in its folder with no MinGW-w64 on `PATH` (3.12) or
  first on `PATH` (3.14), the build takes MinGW-w64; without it, the runners' own MinGW-w64 (GCC
  15.2.0) is left out and the second attempt builds with MSVC. A step checks which toolchain each build took and why. The
  MinGW-w64 jobs run 11 tests that MSVC's skip: the instruction-set dispatch's (filters, resize,
  unmix), the NaN rules of the filters' fused chains, and the one libgomp-1.dll with the I/O
  packages. No local Windows machine runs the port's tests routinely.
- **Windows 10** (one run of the suite on a Windows 10 22H2 machine, 2026-11-19, with the
  libraries' 1.8.0 wheels): the results of the runners but for two differences of that machine,
  its C runtime's `ldexp` (above; with MSVC the detection fits' correctly rounded exp still
  depends on it, not with MinGW-w64) and long paths, which were off there (install guide,
  "Windows: long paths").
- **What the CI shows** besides the tests: the build information (compiler, flags, OpenMP
  runtime), the CPU and NumPy's SIMD dispatch and OpenBLAS kernels, the OpenMP runtimes found,
  and the "Oracle key probe (Windows)" step (tests/platform/key_probe.py), which prints what
  goes into the keys of oracle cases whose keys differed on Windows (each input file's size and
  hash), to compare with Linux.
- **The kernels' bits on Windows** are those of tests/platform/test_kernel_hashes.py there:
  every pinned case must hold, and does: with MSVC, on Python 3.12 and 3.14, every pinned
  digest equals Linux's (the CI, measured 2026-11-19; before the collision-free cases only
  `specials.warp_cubic` differed there). The exact oracle cases, which compare the port's
  outputs with MATLAB's digests, hold on Windows too (the CI is green); on macOS ARM with the
  1.8.0 libraries they fail only where they fail on Linux with them, apart from the NaN signs
  above. The FFT-based digests can differ by the UCRT's cos and sin; `--save` and `--compare`
  measure them where a run's files can be fetched.

## Writing tests that pass on every system

- Make inputs from exact arithmetic: `testing.synth`'s `CounterRNG` (Philox, the same bits
  everywhere; its `normal` uses correctly rounded operations) and literals. No NumPy
  transcendental ufuncs or libm for inputs, and no `re + 1j * im` for complex data with
  infinities (`0 * Inf` is an invalid operation): set the real and imaginary parts.
- Write text files with `newline="\n"`, build paths with `pathlib`, compare normalized paths,
  take temporary folders from pytest (`tmp_path`), and run no shell commands; a test that needs
  POSIX tools skips on Windows with that reason.
- Where a result can only match on the reference platform, skip with a precise reason where a
  fingerprint shows the platform differs (`testing.fft_reference.digests_hold_here()` for
  MATLAB's FFT digests).
- A difference that a system still has is a strict xfail with its reason on that system
  (`ARM_NAN` in tests/platform/_kernel_cases.py), so that the fix shows.

## Known problems

- **The mex fits' covariance of a singular fit** (`fit.fit_gaussian3d_mex`'s `prm_std` and `C`
  where the Jacobian is singular at the result): its NaNs come from 0 * Inf in the back
  substitution (a zero on R's diagonal), negated in the next step, so they have both signs, and
  which one a sum of two takes is the compiler's choice of operand, on every system: an edit near
  `covariance()` changed it on Linux with the same GCC. The signs carry no information, and
  MATLAB's values for such fits were never measured (parity row D5 compares the nonlinear fits
  at 1e-6). `detection.fit_mex.fits` pins the NaNs' places, not their signs.
- **A call that stalls in the kernel (Linux).** On a machine whose free memory has no 2 MB blocks
  left, making NumPy's large arrays can take seconds to minutes: NumPy asks for huge pages, and the
  kernel compacts memory first. The port's jobs, workers and commands avoid it ([jobs.md](jobs.md),
  "Huge pages"), but importing `petakit5d` in your own Python changes nothing: there, run
  `export NUMPY_MADVISE_HUGEPAGE=0` before you start Python. The signs: nearly all of the process's
  CPU time is system time, the last two columns of `grep Normal /proc/buddyinfo` (free blocks of 2
  and 4 MB per memory node) are near 0, and `compact_stall` in `/proc/vmstat` rises.
- **Forked children** (`fork()`: Linux's default start method of `multiprocessing` before Python
  3.14, PyTorch's DataLoader workers) **work on Linux**
  ([decisions/0012](decisions/0012-fork.md)): before every fork the package releases the forking
  thread's OpenMP team (GNU libgomp keeps it, and a child's region of more than one thread waited
  for its missing threads), waits for pocketfft's transforms in flight (a child makes its own
  pool at its first transform that needs one) and holds the FFT planner lock. The child's
  kernels run with the threads they ask for and give the parent's bits; cpp-tiff's reads and
  writes work there too, through the same release, while the modules share its runtime.
  - **The cost of a fork:** the package's hook releases the team with Python's interpreter lock
    dropped, so with another Python thread busy the fork waits about one switch interval (5 ms)
    to get it back. Then, holding the interpreter lock, the fork waits briefly (from 0.2 ms,
    about 10 ms at most) while threads of the process are ending, and for native FFTs in flight
    on other threads (seconds for a large volume); every other Python thread waits with it.
    Python threads starting and ending around the fork lengthen the wait a little.
  What remains:
  - **A fork right after threads that ran OpenMP regions ended**, where the unwinder takes the
    loader's lock (glibc before 2.35, or a libgcc without `_dl_find_object`: RHEL 8 and 9,
    conda-forge): their teams' workers unwind through that lock as they end, and a child forked
    in that instant gets a held copy, which nothing releases; it then hangs at its next fork,
    C++ exception or module load. The wait narrows the race, it doesn't close it (measured on
    such a system: 0 hangs in 3,000 forks right after one such thread ended, 0 in 3,000 while
    one ended handing the interpreter lock back to the forking thread, 0 in 600 right after four
    ended at once on busy CPUs).
  - **A fork that skips Python's fork hooks while it holds the interpreter lock**
    (`subprocess` with `user=`, `group=` or `extra_groups=`, a fork through ctypes), beside
    another thread inside `dl_iterate_phdr` with a Python callback (threadpoolctl's scan of the
    loaded libraries), where the unwinder takes the loader's lock: the release then runs with
    the interpreter lock held, and the parent can deadlock.
  - **A process forked without exec while the modules' OpenMP runtime was already loaded**, by
    its parent (cpp-zarr's or cpp-tiff's regions there) or by itself before it imported the
    package: if the parent had a team on the forking thread, the process's first thread keeps
    it, and it can't be released. Kernels of more than one thread then hang on that thread, and
    in children forked from that thread, as before this handling (they run on other threads, and
    with one thread). A warning says so once per process (`petakit5d:core:forkedBeforeImport`).
    When the parent maps no such runtime (the process loaded it itself), the package knows that
    no team came and clears the mark. Import `petakit5d` before cpp-zarr and cpp-tiff in every
    process, and before forking, or use `spawn` or `forkserver`.
  - **Two OpenMP runtimes** (`PK5D_OPENMP_SHARE=OFF`, or I/O wheels with another libgomp,
    decision 0008): the release covers the modules' runtime only; before cpp-tiff 1.8.2, cpp-tiff's
    calls in a child hung after the parent's cpp-tiff regions (it had no fork handling of its own);
    1.8.2 runs them on a new thread in a child, as cpp-zarr does, so they work. Since cpp-tiff
    and cpp-zarr 1.9.0 (2026-12-09) a process that also loaded Parallel_Imaris_Writer 1.3.1 mapped
    its libgomp as a second runtime on Linux (`libgomp-e985bcbb.so.1.0.0` against the 1.9.0
    wheels' `libgomp-6a29c32d.so.1.0.0`), which the package's guard doesn't release; 1.4.0 and
    1.5.0, the `imaris` extra's floor since 2026-12-23, bundle the 1.9.0 wheels' file, so the
    process has one runtime again.
  - **A libgomp without `omp_pause_resource_all`** (GCC 8 or older as the runtime): the build
    warns, the modules still share the runtime, and each forked child warns once
    (`petakit5d:core:forkUnguarded`); its kernels of more than one thread can hang.
  - **macOS** (measured in the macOS CI jobs, Python 3.12 and 3.14): every
    fork test of tests/platform/test_fork.py passed, the kernels' cases in children included;
    the modules use LLVM's libomp there, whose fork handling is observed, not read. pocketfft's
    pools and the planner lock are guarded as on Linux. cpp-tiff and cpp-zarr each bundle a
    libgomp of their own on macOS, which the package can't release: before cpp-tiff 1.8.2,
    `io.read_tiff` and `io.write_tiff` with more than one thread hung in a forked child after the
    parent's tiff calls of more than one thread on the forking thread (not tested there; 1.8.2
    runs its calls on a new thread in a child, per its release notes). Windows has no `fork`.
  - Python 3.12 and later warn (`DeprecationWarning`) at a fork of a process with threads,
    such as cpp-zarr's I/O threads: Python's warning, not the package's.
- **x86-64: where NaNs of other bits meet, the filters' one-value plain sums and the deskew
  kernels' AVX2 build** give the compiler's choice of operand, not MATLAB's (the counts above):
  the filters along x on imfilter's sparse path (13 of 159 NaNs measured), and every deskew
  kernel (3 to 9% of the NaNs where many meet). ARM computes MATLAB's; x86-64 keeps the code it
  compiled before (its modules disassemble as before), as for imwarp below. Data from MATLAB hold
  MATLAB's NaN only, for which the choice changes no bits.
- **The deskew mex's scalar tails:** where NaNs of other bits meet in the rows past
  floor(len / 8) * 8 of the warp's and the fused kernel's lines, the mex binary takes other
  operands than its source as written (the interpolation mex's tails do not), so the builds
  without AVX2 differ from it there (0.5 to 1.3% of the NaNs measured, all in those rows); their
  other rows give the mex's bits.
- **MATLAB's conv2 and convn of small arrays** take other sums than the port's, on every system
  (measured, black box): below about 24 rows and columns (2-D) or 16 planes (3-D) MATLAB adds
  plain products (each rounded) over the overlap, with the array of fewer elements as the taps,
  in column-major order (3-D: z, then x descending, then y). The port has fused chains over the
  kernel there, and for a kernel larger than the image in every dimension plain sums in
  column-major order in 3-D too. Random data differ in the last bits in up to about half of the
  values, and where NaNs of other bits meet the NaN can differ (a plain sum keeps a product's
  default NaN at 0 * Inf + NaN, a fused tap the addend's). A kernel larger in every dimension
  than an image of 10 or more rows (2-D) or 8 or more planes (3-D), and 9 x 9 kernels, take forms
  not identified yet. The port's own code calls neither function. With Inf or NaN in a kernel,
  which values are Inf, NaN or finite was MATLAB's in every case probed (small and large, 2-D
  and 3-D, swapped; no 9 x 9 kernel): the sums cover the overlap only, as MATLAB's.
- **Windows: the filters' fused taps call the C runtime's `fma`** (MSVC builds have no dispatch).
  Its invalid operations give x86's NaN (`specials.filters_infinities` holds there); its NaN where
  NaNs of other bits meet, and at 0 * Inf + NaN, is not measured (the fused chains' tests skip
  there); glibc's (with the FMA instruction) is the instruction's.
- **x86-64: imwarp's NaN where NaNs of other bits meet** is the compiler's choice of operand,
  not MATLAB's first as written, in 49 of 78 measured inputs (above), and changes with the build
  (the stable-ABI build flipped 2 voxels of a case that let them meet). ARM computes MATLAB's.
  The same recomputation on x86-64 slowed cubic down by 5 to 10% when it was measured (uint16
  too, whose code it does not touch), through GCC's inlining of `Extended`'s end values into the
  voxel loop, which followed any change to `cpp/warp/warp.cpp`. The rows that need end values
  are now fetched outside the loop (`extended_row`), so that cost may be gone; it has not been
  measured again. Data from MATLAB hold MATLAB's NaN only, for which the choice changes no bits.
