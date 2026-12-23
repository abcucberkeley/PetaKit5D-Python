# PetaKit5D-Python: instructions for coding agents

> **Keep this file current.** It describes the branch or tag you are reading it on. A change that alters
> anything stated here (an install step, a command or option, an environment variable, a supported system or
> version, a build, test or release step) updates this file in the same commit, and
> `python tools/check_agents_md.py` must pass. If something here is wrong, fix it; do not work around it.
>
> Checked against release `1.0.0rc3`.

## What this is

The Python port of MATLAB PetaKit5D: light-sheet image processing (deskew and rotation, deconvolution,
stitching, conversions and tools, the microscope pipeline, point detection and tracking, SIM reconstruction, a
job framework for Slurm) with MATLAB's results and files. C++ kernels; optional CUDA paths through CuPy; files
through the packages `cpp-tiff`, `cpp-zarr` and `parallel-imaris-writer`.

- Ships: the PyPI package `petakit5d` (import `petakit5d`) with the commands `pk5d` and `pk5d-master`.
- Runs on: Python 3.11 to 3.14; Linux x86-64 (glibc 2.28 or newer), macOS 13 or newer on Apple silicon,
  Windows x86-64. Needs: nothing else; a GPU is optional.
- Status: maintained; it succeeds MATLAB PetaKit5D and PyPetaKit5D. License: BSD-3-Clause. Docs: `docs/index.md`.

## Use it

### Install and check

```sh
# in a new virtual environment (python -m venv), activated:
pip install "petakit5d>=1.0.0rc3"        # takes petakit5d's candidates; --pre would take NumPy's too
pip install "petakit5d[gpu]>=1.0.0rc3"   # with the GPU packages: CuPy, CUDA's runtime and NVRTC, cuFFT
pip install .                            # from a clone: needs a C++17 compiler with OpenMP
pk5d list                                # check: prints the ported functions, by Python and MATLAB name
python -c "import petakit5d; print(petakit5d.__version__)"
```

PyPI has wheels only: no compiler, but on Linux pip 20.3 or newer. Extras: `gpu`, `figures`, `n5`, `formats`,
`imaris`, `basic` (then `pip install --no-deps basicpy==2.0.0`), in a clone `test`, `dev`: `docs/guide/install.md`.

### Main entry points

Every function can be called three ways (`docs/guide/index.md`): the Python API (snake_case, NumPy values),
`petakit5d.matlab` (MATLAB's names and values), and `pk5d <function>` (`pk5d-master` takes the compiled MATLAB
master's strings: `docs/cli.md`). Don't guess a parameter: `pk5d doc <function>` prints parameters, defaults
and MATLAB names; `docs/MATLAB_MAPPING.md` lists every function.

```python
from petakit5d.deskew_rotate import deskew_rotate_dataset
from petakit5d.io import read_tiff

data = "/mnt/projects/embryo_2024/"  # results in its subfolder DSR/
# parse_cluster=False: run in this process and submit no jobs (see "Jobs and schedulers")
deskew_rotate_dataset(
    [data], xy_pixel_size=0.108, dz=0.3, channel_patterns=["CamA_ch0"], parse_cluster=False
)
vol = read_tiff(data + "DSR/tile_CamA_ch0.tif")  # its input's name; NumPy (z, y, x), C order
```

- From the command line: `pk5d crop_dataset <folder> '[0, 0, 0, 50, 100, 100]' --parse-cluster=false`; in
  Python `petakit5d.tools.crop_dataset` (results in `<folder>/Cropped/`). Others: `petakit5d.stitch.stitch_dataset`,
  `petakit5d.decon.decon_dataset`, `petakit5d.tools.imaris_conversion_dataset`, `petakit5d.pipeline.automatic_processing`.
- Python API and `pk5d`: volumes `(z, y, x)`; boxes `(z0, y0, x0, z1, y1, x1)`, 0-based and end-exclusive;
  sizes `(z, y, x)`. `petakit5d.matlab`, `pk5d-master`, config and parameter files: MATLAB's values, boxes
  `[ymin xmin zmin ymax xmax zmax]`, 1-based and inclusive; sizes `[y x z]`. Both have the same defaults:
  MATLAB's, but for the decon's below and all-zero chunks of zarr DSR results (parity row F11).
- For example `matlab.XR_crop_dataset(folder, [1, 1, 1, 100, 100, 50], resultDirName="Cropped", parseCluster=False)`
  (`from petakit5d import matlab`); `decon_dataset([folder], psf_fullpaths=[...], channel_patterns=[...], dz_psf=...,
  background=100)` takes one PSF per channel pattern.
- Results are MATLAB's bit for bit on Linux with the exact FFT backend; else last bits differ in FFT-based and
  a few other steps (`docs/guide/index.md`, "Results"). Deliberate differences: `docs/parity/index.md`.
- Deconvolution defaults to OMW (`rl_method='omw'`; MATLAB's wrappers: 'simplified') with
  `decon_iter` by the method: 2 for OMW, 15 for the others; a value given wins (parity row DC3).
  MATLAB's result: `rl_method='simplified'`, `decon_iter=15`; its OMW: `fft_padding='none'`,
  `gpu_spectra='full'` (its RLdecon, `rl_decon_file`: OMW, `decon_iter=15`).
- OMW deconvolution pads axes whose size has a prime factor above 13 to 7-smooth sizes (mirror) by
  default (`fft_padding`, Python-only; RL keeps MATLAB's result unless `fft_padding='mirror'`): faster
  on an A100 and the CPU, about even on a Titan V; the GPU memory check up to 1.30x (full spectra), so a
  block batch near the GPU's limit can fail; results differ near the
  ends (more with many iterations) (parity row DC2).
- OMW on a GPU runs on half spectra by default (`gpu_spectra='half'`, Python-only): faster FFTs, other last
  bits (DC4). Off by default: `edge_fill='lines'` (`'mean'`: x only), for empty voxels beside the data (DC5):
  `docs/guide/index.md`, "Results". Tests that compare OMW with MATLAB name MATLAB's `fft_padding` and `gpu_spectra`.
- Worked examples with real imaging parameters: the demo scripts `examples/phase1/*.py`; their data downloads,
  and how to deconvolve deskewed and rotated data: `docs/guide/examples.md`, "The datasets".

### Environment variables and settings

| Name | Effect |
|---|---|
| `PETAKIT5D_FFT` | CPU FFT backend: `permissive` (default, built in), `exact` (FFTW libraries you supply) or `auto` |
| `PETAKIT5D_FFTW` | the folder (or the two paths) of the FFTW libraries for `exact` (`docs/guide/install.md`) |
| `PETAKIT5D_GPU_IO` | GPU reads and writes of the GPU deconvolution and large-file deskew/rotation: `auto` (default; the decon writes from GPU memory where its timings say it is faster, and in block tasks of 3 or more batches on compute capability 7.0 or 8.0), `on` (wherever the write can run), `read`, `off`, `required` (`docs/guide/gpu_io.md`) |
| `PETAKIT5D_CACHE_DIR` | where the CUDA kernels compiled at run time are cached |
| `CUDA_VISIBLE_DEVICES` | the GPUs that may be used; empty: none |

### GPU

- Optional, for deconvolution, SIM reconstruction and large-file deskew/rotation. Needs an NVIDIA GPU
  (Volta or newer), a driver for CUDA 12 and the `gpu` extra; no CUDA toolkit; tested on Linux only (`docs/decisions/0003-gpu.md`).
- Check it: `python -m petakit5d.gpu.selftest` (exit status 0: all checks passed; 1: one failed; 2: no GPU).
- Deconvolution: `gpu_job=True` (default False; `pk5d doc decon_dataset`), also with `parse_cluster=False`.
  Without a usable GPU it raises `NoUsableGPUError`; only a file too large for the GPU runs on the CPU. SIM:
  `use_gpu=True` (the default) runs on the CPU, with no warning, when no GPU is usable.
- Large-file deskew/rotation: `gpu_job=True` (default False), uint16, linear; otherwise, or with no usable
  GPU, on the CPU, same voxels (`docs/guide/gpu_io.md`).
- The GPU deconvolution reads and writes via GPU memory, zarr only with nvCOMP, which
  the extra installs on Linux x86-64 (`docs/guide/gpu_io.md`, "Getting nvCOMP").
- Under `auto`, which zarr chunks hold GPU-compressed bytes can vary run to run (`read`, `off`: never); voxels never do.
- The extra pins cuFFT, which can conflict with PyTorch's CUDA wheels (`docs/release.md`, "The GPU extra").

### Threads and memory

- A call uses every CPU the process may use (CPU affinity, cgroup quota), whatever `OMP_NUM_THREADS` says. Limit
  it with `num_threads` where a function takes it (file and volume functions: `pk5d doc`); the dataset functions
  take none: set the CPU affinity (`taskset`, `os.sched_setaffinity`; `docs/conventions.md`, "Threads, memory, ids").
- In every process, import `petakit5d` before `cpptiff` and `cppzarr`, and before a pool forks its workers;
  give each worker `num_threads` (`docs/guide/index.md`, "Results"). The import sets `GOMP_SPINCOUNT`
  unless `GOMP_SPINCOUNT` or `OMP_WAIT_POLICY` is set (`docs/conventions.md`).
- Dataset functions hold whole tiles in memory; the demos' reference runs had 450 GB (`docs/guide/examples.md`).

### Jobs and schedulers

- **Dataset-level functions submit Slurm jobs by default** (`parse_cluster=True`, when `sinfo` is found).
  Pass `parse_cluster=False` to run in the calling process. The tiff-to-zarr conversion and the stitching's
  tile preparation may still start a pool of local processes; `local_worker_num=1` keeps them in this one.
- **`automatic_processing` waits for new files by default** (`streaming=True`): it ends once none has come for 10
  minutes (`max_modify_time`; more for a slower acquisition). For data that are complete pass `streaming=False`.
- A cluster's settings: configuration files (`config_file`, `gpu_config_file`; else those of `PETAKIT5D_CONFIG_FILE`
  and `PETAKIT5D_GPU_CONFIG_FILE`): `docs/guide/cluster.md`.

### Limits and pitfalls

- Dataset functions write results into subfolders of the data folder, and job logs beside it (`job_log_dir`).
- Errors carry MATLAB's identifier in `.identifier` (the port's own: `petakit5d:<area>:<name>`); `pk5d` exits 0,
  1 (the function raised, or a tool's tasks failed) or 2 (usage error), `pk5d-master` 0 or 249 (any error).
- Windows: paths longer than 260 characters fail unless long paths are enabled (`docs/guide/install.md`).
- Not supported: Python 3.15, free-threaded Pythons, Intel Macs, Linux on ARM. `pk5d list --all` adds the
  functions not ported yet.

## Work on it

### Layout

```text
src/petakit5d/   the package, one subpackage per area; params/ is the registry that declares every function
cpp/<group>/     C++ kernels: a folder with a CMakeLists.txt becomes petakit5d._ext.<group>; cpp/cuda/: GPU sources
examples/        the MATLAB demos in Python
tests/           pytest, one folder per area; tests/oracle_matlab/ is the MATLAB side of the oracle harness
docs/            guide/, conventions, decisions/ (records), parity/ (differences from MATLAB)
tools/           checks and generators        requirements/   pinned environments (*.in are their inputs)
```

Generated, never edited by hand: `docs/MATLAB_MAPPING.md` (`python tools/gen_mapping.py`) and
`docs/test_map/README.md` (`python tools/check_test_map.py docs`). Kept as shipped: `cpp/fft/third_party/`.

### Build

Needs Python's headers (Linux distributions: `python3-dev` or `python3-devel`) and a C++17 compiler with
OpenMP: GCC 9 or newer on Linux; Apple Clang and `brew install libomp` on macOS; on Windows
`bash tools/get_mingw.sh` fetches the toolchain (`docs/platforms.md`). From the repository's root:

```sh
# in a new virtual environment (python -m venv), activated:
pip install ".[dev,figures,n5,imaris]"  # builds the modules (about a minute); pytest, ruff, the suite's extras
# or, in another new one, the pinned packages (Linux, Python 3.12) and an incremental build outside the clone:
pip install -r requirements/linux-x86_64-py312.txt
cmake -S . -B ../pk5d-build -G Ninja && cmake --build ../pk5d-build
export PYTHONPATH=$PWD/src PETAKIT5D_EXT_DIR=$PWD/../pk5d-build/petakit5d/_ext
```

### Test

```sh
python -m pytest -q tests/test_smoke.py tests/test_openmp_runtime.py   # quick: the modules load (seconds)
python -m pytest -v -rfEx --timeout=900                                 # the suite, as CI runs it
ruff check . && ruff format --check .                                   # lint and format, as CI runs them
python tools/gen_mapping.py --check                                     # the generated mapping is current
```

- Cost: the suite took 28 minutes on 8 CPUs (Linux, Python 3.12), with about 10 GB of memory, plus 5 GB of
  temporary files; it uses every CPU it may use. Before a commit: the suite, ruff and the generator's check pass
  (`ruff format` also checks the `python` blocks of Markdown files, this one's included). CI's ruff is the one
  in `requirements/linux-x86_64-py312.txt`; the `dev` extra's may be newer and find other things.
- Markers: `gpu`, `cluster`, `demodata`, `slow`, `oracle`; the first three skip unless what they need is there.
- Oracle tests compare with MATLAB references kept in the repository (no MATLAB needed to run them); a new
  or changed case needs a reference made with MATLAB (`docs/testing.md`).

### Tests that CI does not run

| Tests | Need | Run |
|---|---|---|
| GPU (marker `gpu`) | a GPU as under "GPU"; `pip install ".[gpu,test,formats]"` | `python -m petakit5d.gpu.selftest`, then `python -m pytest -m gpu` (4 minutes and 6 GB of memory on a Titan V with 8 CPUs; tests whose references come from another GPU model skip): after a change to GPU code (`cpp/cuda/`, `src/petakit5d/gpu/`, the modules that use it), and before a release |
| a real cluster (marker `cluster`; CI uses a one-node Slurm) | `PETAKIT5D_TEST_SLURM_CONFIG`: a cluster configuration file; `PETAKIT5D_TEST_SLURM_SCRATCH`: a folder every node sees | `python -m pytest tests -m cluster` |
| the reference store, MATLAB's sources, the exact FFT backend | `PETAKIT5D_GOLDEN_DIR`, `PETAKIT5D_ORACLE_DIR` (`docs/testing.md`); FFTW libraries, `PETAKIT5D_FFTW` and `PETAKIT5D_FFT=exact` | the suite with them set |
| demo data (marker `demodata`) | `PETAKIT5D_DEMO_DATA`: the folder of the demo datasets (downloads: `docs/guide/examples.md`, "The datasets"); a test skips without its dataset, some also without the reference store or an extra | `python -m pytest -m demodata` (about 200 s, 26 GB of memory) |

### CI

- `.github/workflows/python.yml`: pushes to `main` and `dev`, pull requests, by hand. The suite on ubuntu-24.04,
  macos-15 and windows-2025 with Python 3.12 and 3.14 (Windows: MinGW-w64 and MSVC), ruff, this file's check and
  `tools/check_extras.py` (each extra resolves, on PyPI as of its date; needs `uv`), the cluster tests
  on a one-node Slurm; every job gates. Limits: 45 min Linux, 120 macOS, 90 Windows, 60 cluster.
- `.github/workflows/wheels.yml`: tags `v*`, the branch `wheels-trial`, by hand. Builds, audits and tests the
  wheels with cibuildwheel, checks them with `tools/check_wheel.py`, and checks that the source distribution
  builds (it is not released). It publishes nothing. CI has no GPU.

### Conventions

- A difference from MATLAB needs a row in `docs/parity/index.md`: proposed, then approved by the maintainers.
- Arrays, boxes, MATLAB's classes and arithmetic: `docs/conventions.md`. NumPy rounds and takes percentiles
  and medians differently from MATLAB: use `petakit5d.matlabcompat` (ruff bans NumPy's outside it).
- Every public function is declared in the registry (`src/petakit5d/params/README.md`, `tools/check_registry.py`).
- Site-specific values come from environment variables only; the repository holds placeholder paths.
- Third-party GPL code and MathWorks' sources are never copied: their behaviour is reproduced from papers,
  documentation and black-box runs (`docs/detection_scope.md`, "Provenance").
- A commit message is one past-tense sentence: what changed, and why. Work goes to `dev`; `main` has releases.

### Releases

- The version is in `src/petakit5d/_version.py` alone (PEP 440: `.dev0` between releases, `rcN` for candidates).
- A release is a tag `vX.Y.Z` on `main` with green CI, the wheels of that tag's `wheels.yml` run and a GitHub
  release with notes; no source distribution. Checklist and notes: `docs/release.md`. Agents prepare a
  release; tagging, uploading and publishing happen only on a maintainer's go.
- The floors of `cpp-zarr`, `cpp-tiff` and `parallel-imaris-writer` in `pyproject.toml` (cpp-zarr's also
  under `[build-system]`) and the lock files in `requirements/` move together.

## Never

- Never commit data files, credentials, or a site's host names, paths, user names or dataset names.
- Never loosen a comparison, tolerance, timeout or marker to make a test pass: find the cause.
- Never add `-march=native`, fast-math or another flag that makes results depend on the machine.
- Never tag, publish or upload without a maintainer's go for that release; never force-push.
- Never add a `CLAUDE.md` or an `AGENTS.override.md`: tools would read it in place of this file.

<!-- agents-md: template 1; modules: gpu compute jobs -->
