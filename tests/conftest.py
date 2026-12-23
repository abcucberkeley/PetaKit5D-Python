"""Shared test set-up.

Markers (declared in pyproject.toml):
  gpu       skipped without a usable GPU (CuPy, a device, CUDA_VISIBLE_DEVICES not empty)
  cluster   skipped unless PETAKIT5D_TEST_SLURM_CONFIG names a cluster config file
  demodata  skipped unless PETAKIT5D_DEMO_DATA names the demo data folder; with arguments
            (dataset folders), also unless that folder holds each of them
  slow      runs by default; deselect with -m "not slow"
  oracle    runs by default; the cases compare with the reference store
            (PETAKIT5D_ORACLE_DIR, PETAKIT5D_GOLDEN_DIR) or with the repo manifests
Site values come only from the environment: PETAKIT5D_ORACLE_DIR, PETAKIT5D_GOLDEN_DIR,
PETAKIT5D_DEMO_DATA, PETAKIT5D_TEST_SLURM_CONFIG, PETAKIT5D_TEST_SLURM_SCRATCH,
PETAKIT5D_TEST_FFTW.
"""

import functools
import os
import sys
from types import SimpleNamespace

import pytest

# the shared fixtures (pk_temp_folder, rng, thread_count, write_volume, ...) for every test
pytest_plugins = ["petakit5d.testing.fixtures"]

# the oracle harness's MATLAB side and the repo's oracle commit live next to these tests; an
# installed petakit5d (site-packages, as in CI) can't find them from its own folder
os.environ.setdefault(
    "PETAKIT5D_ORACLE_HARNESS",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "oracle_matlab"),
)

# (a user's own config files are not the tests')
for _name in ("PETAKIT5D_CONFIG_FILE", "PETAKIT5D_GPU_CONFIG_FILE"):
    os.environ.pop(_name, None)

SITE_VARIABLES = (
    "PETAKIT5D_ORACLE_DIR",
    "PETAKIT5D_GOLDEN_DIR",
    "PETAKIT5D_DEMO_DATA",
    "PETAKIT5D_TEST_SLURM_CONFIG",
    "PETAKIT5D_TEST_SLURM_SCRATCH",
    "PETAKIT5D_TEST_FFTW",
    "PETAKIT5D_EXT_DIR",
    "PETAKIT5D_REALDATA_MATLAB",
    "PETAKIT5D_REALDATA_GPU",
)


@functools.cache
def gpu_skip_reason() -> str | None:
    """Why GPU tests can't run here, or None. CuPy is imported only if devices are visible."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip() in ("", "-1", "NoDevFiles"):
        return "CUDA_VISIBLE_DEVICES hides all GPUs"
    try:
        import cupy
    except Exception as err:  # ImportError, or a CUDA library that fails to load
        return f"CuPy not importable ({type(err).__name__}: {err})"
    try:
        count = cupy.cuda.runtime.getDeviceCount()
    except Exception as err:
        return f"no CUDA device ({type(err).__name__}: {err})"
    return None if count > 0 else "no CUDA device"


def _path_skip_reason(variable: str) -> str | None:
    value = os.environ.get(variable)
    if not value:
        return f"{variable} is not set"
    if not os.path.exists(value):
        return f"{variable} does not exist"
    return None


def _demo_folder_skip_reason(item) -> str | None:
    """the first dataset folder the item's demodata marks name that PETAKIT5D_DEMO_DATA lacks"""
    root = os.environ.get("PETAKIT5D_DEMO_DATA", "")
    for mark in item.iter_markers("demodata"):
        for folder in mark.args:
            if not os.path.isdir(os.path.join(root, folder)):
                return f"PETAKIT5D_DEMO_DATA has no folder {folder}"
    return None


@pytest.fixture
def stat_shows(monkeypatch):
    """stat_shows(path, mtime, size=None): os.stat gives the file's time as mtime (s), and its
    size as size, as on NFS, where a machine can see another one's write only a minute later (an
    opened file has the server's values)"""
    if os.name == "nt":
        pytest.skip("The time of a marker is stat's on Windows.")
    shown: dict[str, tuple] = {}
    stat = os.stat

    def cached(path, *a, **kw):
        st = stat(path, *a, **kw)
        if shown and isinstance(path, (str, os.PathLike)):
            t, size = shown.get(os.path.normpath(os.fspath(path)), (None, None))
            if t is not None:
                size = st.st_size if size is None else size
                ns = int(t * 1e9)  # (the change time is as late as the others)
                return SimpleNamespace(
                    st_mode=st.st_mode, st_size=size, st_mtime=t, st_mtime_ns=ns, st_ctime_ns=ns
                )
        return st

    def show(path, mtime, size=None):
        shown[os.path.normpath(os.fspath(path))] = (mtime, size)

    monkeypatch.setattr(os, "stat", cached)
    return show


@pytest.fixture
def opened(monkeypatch):
    """the files opened to ask the file server for their times (names, in order)"""
    if os.name == "nt":
        pytest.skip("The time of a file is stat's on Windows.")
    names: list[str] = []
    real = os.open

    def spy(path, *a, **kw):
        names.append(os.path.basename(os.fspath(path)))
        return real(path, *a, **kw)

    monkeypatch.setattr(os, "open", spy)
    return names


def pytest_collection_modifyitems(config, items):
    reasons = {}
    for item in items:
        for marker, check in (
            ("cluster", lambda: _path_skip_reason("PETAKIT5D_TEST_SLURM_CONFIG")),
            ("demodata", lambda: _path_skip_reason("PETAKIT5D_DEMO_DATA")),
            ("gpu", gpu_skip_reason),
        ):
            if item.get_closest_marker(marker) is None:
                continue
            if marker not in reasons:
                reasons[marker] = check()
            reason = reasons[marker]
            if marker == "demodata" and not reason:
                reason = _demo_folder_skip_reason(item)
            if reason:
                item.add_marker(pytest.mark.skip(reason=f"{marker}: {reason}"))


def pytest_report_header(config):
    import petakit5d

    lines = [
        f"petakit5d {petakit5d.__version__} from {os.path.dirname(petakit5d.__file__)}",
        f"python {sys.version.split()[0]}, OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}, "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
        "site variables set: "
        + (", ".join(v for v in SITE_VARIABLES if os.environ.get(v)) or "none"),
    ]
    return lines


@pytest.fixture(autouse=True)
def _zarr_decode_state():
    """a test's zarr decode error is not the next test's (jobs.tasks.process_spoiled: a job run in
    this process would start itself again)"""
    yield
    zarr = sys.modules.get("petakit5d.io.zarr")
    if zarr is not None:
        zarr._decode_failed = zarr._suspect = False


@pytest.fixture
def late_looks_at_once(monkeypatch):
    """the looks for late files (files.LATE_FILE_TIME) on a clock that their pauses move, so that a
    test of missing files doesn't wait"""
    from petakit5d.jobs import files

    now = [0.0]
    monkeypatch.setattr(files, "_pause", lambda t: now.append(now.pop() + t))
    monkeypatch.setattr(files, "_clock", lambda: now[0])
