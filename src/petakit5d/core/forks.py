"""``fork()`` and the package's own threads and locks (``docs/decisions/0012-fork.md``).

A child made by ``fork()`` has only the forking thread. A thread pool the module keeps has no
threads there, though its executor says it has (work handed to it never runs), and a lock that
another thread held at the fork stays held. ``renew_in_child`` makes such module globals anew in
the child; the C++ modules' OpenMP teams, pocketfft's pools and their locks have handlers of
their own (``petakit5d._ext.core``, ``cpp/fft``).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

__all__ = ["ForkWarning", "renew_in_child"]


class ForkWarning(UserWarning):
    """The kernels of a forked child can hang (the port's identifiers
    ``petakit5d:core:forkedBeforeImport`` and ``petakit5d:core:forkUnguarded``)."""

    def __init__(self, message: str, identifier: str):
        super().__init__(message)
        self.identifier = identifier


def renew_in_child(namespace: dict[str, Any], **make: Callable[[], Any]) -> None:
    """After a fork, in the child, set each named global of ``namespace`` (a module's
    ``globals()``) to a new ``make[name]()``: kept thread pools (``_POOLS=dict``) and module
    locks (``_LOCK=threading.Lock``). The data the locks guard is kept. Nothing where there is no
    ``fork`` (Windows)."""
    for name in make:
        if name not in namespace:
            raise KeyError(f"renew_in_child: the module has no global {name!r}")
    if not hasattr(os, "register_at_fork"):
        return

    def renew() -> None:
        for name, new in make.items():
            namespace[name] = new()

    os.register_at_fork(after_in_child=renew)
