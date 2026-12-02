"""petakit5d.core.forks: module globals made anew in a forked child (decision 0012)."""

import os
import signal
import threading
import time
import types
import warnings

import pytest

from petakit5d.core.forks import ForkWarning, renew_in_child


def _wait(pid: int, limit: float) -> int | None:
    """the child's wait status, or None when it did not end in time (then killed)"""
    end = time.monotonic() + limit
    while time.monotonic() < end:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            return status
        time.sleep(0.01)
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    return None


def test_an_unknown_global_is_refused():
    with pytest.raises(KeyError, match="_NOT_THERE"):
        renew_in_child({"_LOCK": None}, _NOT_THERE=threading.Lock)


def test_the_warning_carries_its_identifier():
    w = ForkWarning("text", "petakit5d:core:forkUnguarded")
    assert isinstance(w, UserWarning) and w.identifier == "petakit5d:core:forkUnguarded"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork on this platform")
def test_a_forked_child_gets_new_globals_and_the_parent_keeps_its_own():
    """a lock another thread holds at the fork is free in the child, a kept pool is new there,
    the data is kept, and the parent's objects stay"""
    mod = types.ModuleType("held")
    mod._LOCK = threading.Lock()
    mod._POOLS = {4: "a pool with threads"}
    mod._DATA = {"kept": 1}
    renew_in_child(vars(mod), _LOCK=threading.Lock, _POOLS=dict)
    lock, pools = mod._LOCK, mod._POOLS
    held, release = threading.Event(), threading.Event()

    def hold():
        with mod._LOCK:
            held.set()
            release.wait(60)

    t = threading.Thread(target=hold)
    t.start()
    assert held.wait(60)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # (fork of a threaded process)
            pid = os.fork()
        if pid == 0:
            code = 3
            try:
                got = mod._LOCK.acquire(timeout=10)
                code = 0 if got and mod._POOLS == {} and mod._DATA == {"kept": 1} else 4
            finally:
                os._exit(code)
        status = _wait(pid, 60)
    finally:
        release.set()
        t.join(60)
    assert status is not None, "the forked child did not end in 60 s (killed)"
    assert os.waitstatus_to_exitcode(status) == 0
    assert mod._LOCK is lock and mod._POOLS is pools


def _lsq_fast_path_allowed():
    from petakit5d.matlabcompat import lsq

    return lsq._scipy_checked()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork on this platform")
@pytest.mark.skipif(not _lsq_fast_path_allowed(), reason="this SciPy is not in lsq.SCIPY_CHECKED")
def test_a_child_forked_during_lsqs_self_check_runs_its_own():
    """lsq's self-check lock, held by another thread at the fork (its first small system), is new
    in the child, which makes its own check and solves (decision 0012's module locks)"""
    from petakit5d.matlabcompat import lsq

    lsq._GATE.clear()
    held, release = threading.Event(), threading.Event()
    check = lsq._self_check

    def slow_check():
        held.set()
        release.wait(60)
        return check()

    lsq._self_check = slow_check
    t = threading.Thread(target=lsq._fast_ok)
    t.start()
    try:
        assert held.wait(60)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # (fork of a threaded process)
            pid = os.fork()
        if pid == 0:
            code = 3
            try:
                lsq._self_check = check
                x = lsq.assignment([[-1.0, 1.0]], [1.0])
                code = 0 if x.tolist() == [-0.5, 0.5] and lsq._GATE == [True] else 4
            finally:
                os._exit(code)
        status = _wait(pid, 60)
    finally:
        release.set()
        t.join(60)
        lsq._self_check = check
    assert status is not None, "the forked child did not end in 60 s (killed)"
    assert os.waitstatus_to_exitcode(status) == 0
    assert lsq._GATE == [True]
