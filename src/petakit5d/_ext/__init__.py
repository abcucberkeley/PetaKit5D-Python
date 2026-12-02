"""The compiled extension modules: ``petakit5d._ext.<group>``, one per folder of ``cpp/``.

Installed modules sit in this folder. A build tree outside the package
(``cmake -S . -B <build>``) is used by setting ``PETAKIT5D_EXT_DIR=<build>/petakit5d/_ext``
(several folders separated by ``os.pathsep``); it is searched before this folder.

``load`` loads ``core`` before any other group: core holds the OpenMP team guard for ``fork()``
(``docs/decisions/0012-fork.md``), which must be in the process before a fork that a C library
makes (Python's own forks load it in a before-fork hook of the package).
"""

import os
import warnings
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType

__all__ = ["available", "cuda_source_dirs", "groups", "load"]

_env_dirs = os.environ.get("PETAKIT5D_EXT_DIR", "")
__path__ = [os.path.abspath(p) for p in _env_dirs.split(os.pathsep) if p] + list(__path__)


_core_checked = False  # core loaded, or tried, by load()
_warned: set[str] = set()


_STALE = "petakit5d:core:forkedBeforeImport"
_STALE_TEXT = (
    "this process was forked without exec while an OpenMP runtime the extension modules use was "
    "already loaded (by its parent, or by this process before petakit5d was imported): if the "
    "parent had used OpenMP threads on the forking thread, kernels of more than one thread hang "
    "on this process's first thread, and so do they in children forked from its first thread "
    "(they run on other threads, and with one thread); import petakit5d before cpp-zarr and "
    "cpp-tiff in every process and before forking, or start processes with spawn or forkserver"
)


def _warn_once(identifier: str, message: str, stacklevel: int = 2) -> None:
    if identifier not in _warned:
        from petakit5d.core.forks import ForkWarning

        _warned.add(identifier)
        warnings.warn(ForkWarning(message, identifier), stacklevel=stacklevel + 1)


def _runtime_at_start(core: ModuleType, names: frozenset[str]) -> bool:
    """whether the modules' OpenMP runtime is among the files mapped at the process's start: the
    shared libgomp by its name (its SONAME), else the toolchain's (libgomp.so.1.*)"""
    shared = core.build_info().get("openmp_shared", "")
    if shared and shared != "off":
        return shared in names
    return any(n.startswith("libgomp.so.1") for n in names)


def _parent_maps_runtime(core: ModuleType, ppid: int) -> bool:
    """whether the parent may hold a team of the modules' runtime: True unless it is still this
    process's parent and its maps can be read and hold no such runtime"""
    if ppid <= 1 or ppid != os.getppid():
        return True
    import petakit5d

    try:
        return _runtime_at_start(core, petakit5d._libgomp_mapped(ppid))
    except OSError:
        return True


def _check_core() -> None:
    """core loaded first, once: its fork guard marks the first thread stale when the process was
    forked without exec (a parent's team may have come with the fork); cleared here when the
    modules' runtime was not in the process at its start, or the parent doesn't map it (this
    process loaded it itself), so that no team came. A mark that stays is warned about once."""
    global _core_checked
    _core_checked = True
    try:
        core = import_module(f"{__name__}.core")
    except ImportError:
        return
    guard = getattr(core, "fork_guard", None)
    if guard is None:
        return
    import petakit5d

    pid, names, ppid = petakit5d._FORK_START
    if pid == os.getpid() and (
        not _runtime_at_start(core, names) or not _parent_maps_runtime(core, ppid)
    ):
        core._fork_guard_clear()
    if guard()["stale"]:
        _warn_once(_STALE, _STALE_TEXT, stacklevel=4)


def _in_forked_child(core: ModuleType) -> None:
    """in a forked child (a new process: its own warnings): warned once when its first thread is
    stale (forked from a stale first thread), and when the modules' runtime is GNU libgomp
    without the guard (no omp_pause_resource_all)"""
    guard = getattr(core, "fork_guard", None)
    if guard is None:
        return
    _warned.clear()
    g = guard()
    if g["stale"]:
        _warn_once(_STALE, _STALE_TEXT)
    if g["needed"] and not g["installed"]:
        _warn_once(
            "petakit5d:core:forkUnguarded",
            "the GNU libgomp the extension modules use (the I/O packages' or the toolchain's) has "
            "no omp_pause_resource_all, so fork() is not guarded: kernels of more than one thread "
            "can hang in this forked child; build against a libgomp of GCC 9 or newer, or start "
            "processes with spawn or forkserver",
        )


def load(group: str) -> ModuleType:
    """Import the extension module of a kernel group, with a hint when it is not built (core is
    loaded first, once)."""
    if not _core_checked:
        _check_core()
    try:
        return import_module(f"{__name__}.{group}")
    except ModuleNotFoundError as err:
        if err.name != f"{__name__}.{group}":
            raise
        raise ModuleNotFoundError(
            f"petakit5d extension module {group!r} is not built (searched {__path__}); "
            "build with 'pip install .' or set PETAKIT5D_EXT_DIR to a build tree's "
            "petakit5d/_ext folder",
            name=err.name,
        ) from None


def available(group: str) -> bool:
    """Whether the extension module of a group can be imported (without importing it)."""
    return find_spec(f"{__name__}.{group}") is not None


def groups() -> list[str]:
    """Names of the extension modules found on the search path."""
    names = set()
    for folder in __path__:
        try:
            entries = os.listdir(folder)
        except OSError:
            continue
        for entry in entries:
            for suffix in EXTENSION_SUFFIXES:
                if entry.endswith(suffix) and entry[: -len(suffix)].isidentifier():
                    names.add(entry[: -len(suffix)])
    return sorted(names)


def cuda_source_dirs() -> list[Path]:
    """Folders with the CUDA kernel sources compiled at run time, in search order.

    The build copies ``cpp/cuda`` to ``<module folder>/cuda``; without a build, the
    source tree's folder is used.
    """
    dirs = [Path(folder) / "cuda" for folder in __path__]
    dirs.append(Path(__file__).resolve().parents[3] / "cpp" / "cuda")
    return [d for d in dirs if d.is_dir()]
