"""PetaKit5D: petabyte-scale 5D image processing for light-sheet microscopy.

Importing the package loads nothing else: NumPy, the I/O packages and the compiled
extension modules are imported by the functions that need them. Subpackages load on first
use (``petakit5d.io``, ``petakit5d.deskew_rotate``, ...).

It sets one variable of the process's environment, before anything loads an OpenMP runtime:
``GOMP_SPINCOUNT=100000``, unless ``GOMP_SPINCOUNT`` or ``OMP_WAIT_POLICY`` is set already, and
notes that it did in ``PETAKIT5D_GOMP_SPINCOUNT`` (``docs/decisions/0007-openmp-spin.md``).

On Linux it also prepares forked children (``docs/decisions/0012-fork.md``): it notes whether the
process was made by ``fork()`` without exec and with an OpenMP runtime already loaded (one read of
``/proc/self/stat``), and loads ``petakit5d._ext.core``, whose handler releases the forking
thread's OpenMP team, before every ``os.fork()`` (``os.register_at_fork``).
"""

import os as _os
import sys as _sys

from petakit5d._version import __version__

__all__ = ["__version__"]

# After each parallel region a libgomp team spins GOMP_SPINCOUNT times before it sleeps
# (300,000 by default: about 11 ms on Skylake servers, 3 ms on Ice Lake ones). A port process
# holds two libgomp runtimes, the one the cpp-zarr and cpp-tiff wheels share and the one of the
# port's modules, and each counts only its own threads, so the idle team of one spins on the
# cores the other's work needs. 100,000 (about 3.6 and 1 ms) still bridges the gaps between
# calls, which a sleeping team needs up to 0.5 ms to cross. libgomp reads the variable once,
# when it is loaded, so it is set here, before any extension module or I/O package is
# imported; a value the user set wins (OMP_WAIT_POLICY implies its own spin). The mark tells
# child processes that the value is the port's, so that programs that aren't the port (MATLAB,
# whose mex files use libgomp too) can be started without it.
_OPENMP_SPINCOUNT = "100000"
_OPENMP_MARK = "PETAKIT5D_GOMP_SPINCOUNT"


def _set_openmp_spin(environ=_os.environ) -> bool:
    """Set GOMP_SPINCOUNT, and the mark, in ``environ`` unless GOMP_SPINCOUNT or
    OMP_WAIT_POLICY is in it; True when it was set here."""
    if "GOMP_SPINCOUNT" in environ or "OMP_WAIT_POLICY" in environ:
        return False
    environ["GOMP_SPINCOUNT"] = environ[_OPENMP_MARK] = _OPENMP_SPINCOUNT
    return True


def _without_openmp_spin(environ) -> dict:
    """A copy of ``environ`` without the GOMP_SPINCOUNT that this package set (in this process
    or a parent), as the user's shell would start a program; the user's own value stays."""
    env = dict(environ)
    mark = env.pop(_OPENMP_MARK, None)
    if mark is not None and env.get("GOMP_SPINCOUNT") == mark:
        del env["GOMP_SPINCOUNT"]
    return env


_set_openmp_spin()

# --- fork() (Linux: GNU libgomp keeps the forking thread's team, whose threads a child lacks) ---
# The start of the process: its pid, and if it was made by fork() without exec, the names of
# the libgomp files mapped then (an OpenMP runtime that came with the fork, maybe with a
# parent's team on the first thread) and its parent's pid. petakit5d._ext.load reads it when
# core first loads.
_FORK_START: tuple[int, frozenset[str], int] = (0, frozenset(), 0)


def _libgomp_mapped(pid: int | str = "self") -> frozenset[str]:
    """the names of the libgomp files a process maps (OSError where /proc can't be read)"""
    with open(f"/proc/{pid}/maps", "rb") as f:
        names = {_os.path.basename(line.split()[-1]) for line in f if b"libgomp" in line}
    return frozenset(n.decode() for n in names if n.startswith(b"libgomp"))


def _process_start() -> tuple[int, frozenset[str], int]:
    """this process's pid, and if it was forked without exec the libgomp files mapped now and its
    parent's pid (an empty set and 0 otherwise, and where /proc can't be read)"""
    pid = _os.getpid()
    try:
        with open("/proc/self/stat", "rb") as f:
            stat = f.read()
        # (PF_FORKNOEXEC, 0x40: the flags, field 9, the 7th after the name in brackets)
        if not int(stat[stat.rindex(b")") + 2 :].split()[6]) & 0x40:
            return pid, frozenset(), 0
        return pid, _libgomp_mapped(), _os.getppid()
    except (OSError, ValueError, IndexError):
        return pid, frozenset(), 0


def _load_fork_guard() -> None:
    """before a fork: core loaded, so that its handler releases the forking thread's OpenMP team
    whoever made it (the port's kernels, cpp-zarr, cpp-tiff), and every child inherits it; the
    release done here, without the interpreter lock (a thread holding the loader's lock may need
    it to finish, while the released workers wait for that lock)"""
    core = _sys.modules.get("petakit5d._ext.core")
    try:
        if core is None:
            from petakit5d._ext import load

            core = load("core")
        before = getattr(core, "_fork_before", None)
        if before is not None:
            before()
    except Exception:  # noqa: BLE001 (not built, or not loadable: nothing to guard)
        pass


def _after_fork_in_child() -> None:
    global _FORK_START
    core = _sys.modules.get("petakit5d._ext.core")
    if core is None:
        _FORK_START = _process_start()
        return
    from petakit5d._ext import _in_forked_child

    _in_forked_child(core)


if _sys.platform.startswith("linux") and hasattr(_os, "register_at_fork"):
    _FORK_START = _process_start()
    _os.register_at_fork(before=_load_fork_guard, after_in_child=_after_fork_in_child)


def __getattr__(name: str):
    # subpackages on first attribute access, so that "import petakit5d" stays cheap
    if name.startswith("_"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    try:
        return importlib.import_module(f"{__name__}.{name}")
    except ModuleNotFoundError as err:
        if err.name == f"{__name__}.{name}":
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
        raise
