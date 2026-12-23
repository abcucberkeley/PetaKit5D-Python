"""What the files of one SIM call share: the OTF of the last PSF, and the one warning of a call
that runs on the CPU although a GPU was asked for.

``one_call`` is open in the thread that runs a call's tasks (``dataset._run``). A job of the
framework runs the tasks of one call only, so its process has one for all its files
(``in_job_process``). Without either (a direct call of a file function) nothing is kept.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from contextvars import ContextVar
from typing import Any

import numpy as np

__all__ = ["file_otf", "one_call", "usable_gpu"]


class _Call:
    """``otf``: the last PSF's (key, OTF); ``said``: [whether the CPU warning was given], a list
    since the threads of one call share it"""

    def __init__(self, said: list[bool]) -> None:
        self.otf: tuple[Any, np.ndarray] | None = None
        self.said = said


_CALL: ContextVar[_Call | None] = ContextVar("petakit5d_sim_call", default=None)
_JOB = _Call([False])


def _call() -> _Call | None:
    from petakit5d.jobs.tasks import in_job_process

    return _CALL.get() or (_JOB if in_job_process() else None)


@contextlib.contextmanager
def one_call(said: list[bool] | None = None) -> Iterator[None]:
    """the files done inside, in this thread, are one call's; its OTF is dropped at the end.
    ``said``: shared by the parts of a call that run in several threads"""
    token = _CALL.set(_Call([False] if said is None else said))
    try:
        yield
    finally:
        _CALL.reset(token)


def usable_gpu(use_gpu: Any, stacklevel: int = 3) -> bool:
    """whether SIM work with ``use_gpu`` runs on a GPU: MATLAB's rule (true with a usable GPU), and
    a ``GPUFallbackWarning`` with the reason, once per call, where it runs on the CPU instead"""
    if not use_gpu:
        return False
    from petakit5d.gpu.device import GPUFallbackWarning, usable_gpu_count
    from petakit5d.sim.recon import warn_every_time

    usable, reason, _ = usable_gpu_count()
    if usable > 0:
        return True
    call = _call()
    if call is None or not call.said[0]:
        if call is not None:
            call.said[0] = True
        why = " ".join(reason.split()).rstrip(".") or "no GPU is found"
        warn_every_time(
            GPUFallbackWarning(
                f"No GPU is usable ({why}), so the SIM reconstruction runs on the CPU "
                "(use_gpu=False asks for the CPU)."
            ),
            stacklevel=stacklevel,
        )
    return False


def _file_state(path: str) -> tuple:
    """a file's path and number, size and times (``jobs.files.change_time_ns``: a copy that sets the
    old modification time back changes it), after it was opened: storage that caches them looks
    again"""
    from petakit5d.jobs.files import change_time_ns

    with open(path, "rb"):
        st = os.stat(path)
        file = (os.path.abspath(path), st.st_dev, st.st_ino)
        return *file, st.st_size, st.st_mtime_ns, change_time_ns(path)


def file_otf(path: str, **options: Any) -> np.ndarray:
    """``sim_psf_to_otf`` of a PSF file. In a call (see the module) the last OTF is taken again
    while the file and every option are the same; it can't be written to."""
    from petakit5d.sim.otf import sim_psf_to_otf

    call = _call()
    if call is None:
        return sim_psf_to_otf(path, **options)

    def key() -> Any:
        try:
            state = _file_state(path)
        except OSError:
            return None
        return state, tuple((k, np.asarray(v).tolist()) for k, v in sorted(options.items()))

    before = key()
    kept = call.otf  # (looked at once: a job process has one for its threads)
    if before is not None and kept is not None and kept[0] == before:
        return kept[1]
    del kept
    call.otf = None  # (its memory, before the next one's)
    otf = sim_psf_to_otf(path, **options)
    # (not one of a file that changed while it was read)
    if before is not None and key() == before:
        otf.flags.writeable = False
        call.otf = (before, otf)
    return otf
