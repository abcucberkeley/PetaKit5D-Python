"""The forking side of test_fork.py (docs/decisions/0012-fork.md).

Each scenario runs in a process of its own, which the test starts in a session of its own and
kills with everything it started. The scenario forks children (and grandchildren), waits for each
with a deadline and kills those out of time; a child writes its Python stack (faulthandler)
before its deadline, and the report names its innermost frame. Nothing here waits without a
limit.

    python _fork_probe.py <scenario> <arguments as JSON>      prints "PROBE <result as JSON>"

Arguments: ``work`` (a folder for the children's results), ``deadline`` (seconds per child, at
least; 60 by default, lower for mutation runs), and the files and digests a scenario reads.
This module imports nothing of the package at its top: some scenarios fork before anything of it
or of OpenMP is loaded (it is also the forkserver's main module there).
"""

from __future__ import annotations

import faulthandler
import hashlib
import itertools
import json
import os
import signal
import sys
import threading
import time
import warnings

# (Python 3.12 and later warn at a fork of a process with threads: cpp-zarr's I/O threads, and
# the scenarios' own)
warnings.filterwarnings("ignore", category=DeprecationWarning, message=r".*fork")

ARGS: dict = {}
_count = itertools.count()
_armed = False  # a faulthandler watchdog in this process (not re-armed in its children)


def deadline(parent_seconds: float = 0.0) -> float:
    """a child's deadline: the probe's, or 50 times the parent's time for the same work"""
    return max(float(ARGS.get("deadline", 60.0)), 50.0 * parent_seconds)


def digest(a) -> str:
    import numpy as np

    a = np.ascontiguousarray(a)
    h = hashlib.sha256(f"{a.dtype.str}{a.shape}".encode())
    h.update(a.tobytes())
    return h.hexdigest()[:24]


def threads_now() -> int | None:
    """the threads of this process (Linux), else None"""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("Threads:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return None


def libgomp_mapped() -> list[str]:
    try:
        with open("/proc/self/maps") as f:
            return sorted({os.path.basename(ln.split()[-1]) for ln in f if "libgomp" in ln})
    except OSError:
        return []


def settle(limit: float = 2.0) -> None:
    """wait (Linux, at most ``limit`` s) until the process's thread count has not changed for 50 ms:
    the teams of threads that just ended are gone. For the scenarios that are not about forks
    right after such an end (where the unwinder takes the loader's lock, a fork then can give the
    child a held copy of it, a race the package narrows but can't close: decision 0012)"""
    end = time.monotonic() + limit
    last, since = threads_now(), time.monotonic()
    while last is not None and time.monotonic() < end:
        time.sleep(0.005)
        now = threads_now()
        if now != last:
            last, since = now, time.monotonic()
        elif time.monotonic() - since >= 0.05:
            return


# the residual race's rounds (T5e, the hand-off): a round's child is waited for at most this long
# (healthy rounds take milliseconds), and a scenario stops after this many hung rounds
ROUND_LIMIT = 10.0
MAX_HUNG_ROUNDS = 5


def _innermost(path: str) -> str:
    try:
        with open(path) as f:
            frames = [ln.strip() for ln in f if ln.lstrip().startswith("File ")]
    except OSError:
        return "no stack written"
    return frames[0] if frames else "no Python frame"


def in_child(
    fn, limit: float | None = None, watchdog: bool = True, normal_exit: bool = False
) -> dict:
    """``fn()`` in a forked child: ``{"result": ...}``, ``{"error": ...}``, or ``{"hang": its
    innermost frame}`` when it did not end in ``limit`` seconds (killed). ``normal_exit``: the
    child ends through the interpreter's exit (its exit handlers and the modules' static
    destructors run; the caller's frames must let SystemExit through), and ``"exit"`` is its exit
    code (negative: the signal that ended it); otherwise it ends with ``os._exit``."""
    global _armed
    limit = deadline() if limit is None else limit
    out = os.path.join(ARGS["work"], f"child_{os.getpid()}_{next(_count)}.json")
    tb = out[:-5] + ".tb"
    pid = os.fork()
    if pid == 0:
        try:
            try:
                if watchdog and not _armed:
                    _armed = True
                    f = open(tb, "w")  # noqa: SIM115 (open until the child ends)
                    faulthandler.dump_traceback_later(max(1.0, 0.8 * limit), file=f)
                res = {"result": fn()}
            except BaseException as e:  # noqa: BLE001
                res = {"error": f"{type(e).__name__}: {e}"}
            with open(out, "w") as f2:
                json.dump(res, f2, default=str)
        finally:
            if not normal_exit:
                os._exit(0)
        raise SystemExit(0)
    end = time.monotonic() + limit
    while True:
        done, status = os.waitpid(pid, os.WNOHANG)
        if done:
            break
        if time.monotonic() > end:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            return {"hang": _innermost(tb)}
        time.sleep(0.002)
    try:
        with open(out) as f:
            res = json.load(f)
    except (OSError, ValueError):
        res = {"error": f"the child left no result (wait status {status})"}
    if normal_exit:
        res["exit"] = os.waitstatus_to_exitcode(status)
    return res


def _volume(shape, dtype="float32", mod: int = 251):
    import numpy as np

    n = int(np.prod(shape))
    return ((np.arange(n, dtype=np.int64) * 7919) % mod).astype(dtype).reshape(shape)


# --- T1, T2: every kernel case in a child; the parent afterwards ---------------------------------


def scenario_cases() -> dict:
    import _kernel_cases as kc

    from petakit5d import _ext, io
    from petakit5d.core.threads import available_cpus

    n = available_cpus()
    if n < 2:
        return {"skip": f"{n} CPU here: the cases run on one thread"}
    core = _ext.load("core")
    pt = core.parallel_threads
    io.read_zarr(ARGS["zarr_matlab"], num_threads=n)
    io.read_tiff(ARGS["tiff"], num_threads=n)
    first, times, children, warm = {}, {}, {}, []
    hung = 0
    t_all = time.perf_counter()
    for name in sorted(kc.CASES):
        t0 = time.perf_counter()
        first[name] = kc.digest(kc.run(name))
        times[name] = time.perf_counter() - t0
        # (a team of n on the forking thread at each fork; the case's own pools are running)
        warm.append(pt(n) == n)
        r = in_child(lambda name=name: kc.digest(kc.run(name)), deadline(times[name]))
        children[name] = r
        if "hang" in r:
            hung += 1
            if hung >= 3:
                break
    seconds = time.perf_counter() - t_all
    counts = in_child(lambda: [pt(k) for k in (2, 3, 4)])
    again = {name: kc.digest(kc.run(name)) for name in sorted(kc.CASES)}
    fftm = _ext.load("fft")
    x = _volume((16, 24, 20))
    return {
        "cpus": n,
        "cases": sorted(kc.CASES),
        "warm": all(warm),
        "first": first,
        "children": children,
        "child_counts": counts,
        "again": again,
        "parent_counts": pt(n),
        "parent_fft": fftm.native_forward(x, 2).tobytes() == fftm.native_forward(x, 1).tobytes(),
        "parent_seconds": sum(times.values()),
        "seconds": seconds,
    }


# --- T3: the orders of loading ------------------------------------------------------------------


def scenario_orders_io_first() -> dict:
    """only cpp-zarr's and cpp-tiff's regions ran (no module of the port loaded), the package
    imported, then a fork"""
    import cpptiff
    import cppzarr

    cppzarr.read_zarr(ARGS["zarr"], num_threads=4)
    cpptiff.read_tiff(ARGS["tiff"], num_threads=4)
    import petakit5d  # noqa: F401

    before = sorted(m for m in sys.modules if m.startswith("petakit5d._ext."))

    def child() -> dict:
        from petakit5d import _ext, io

        out = {"pt2": _ext.load("core").parallel_threads(2)}
        out["read_zarr_matlab"] = digest(io.read_zarr(ARGS["zarr_matlab"], num_threads=2))
        if ARGS["shared"]:
            a = io.read_tiff(ARGS["tiff"], num_threads=2)
            out["read_tiff"] = digest(a)
            p = os.path.join(ARGS["work"], f"written_{os.getpid()}.tif")
            io.write_tiff(a, p, num_threads=2)
            out["write_tiff"] = digest(io.read_tiff(p, num_threads=1))
        return out

    return {"ext_before_fork": before, "child": in_child(child)}


def scenario_orders_other_group_first() -> dict:
    from petakit5d import _ext

    _ext.load(ARGS["group"])
    core = sys.modules.get("petakit5d._ext.core")
    return {"core_loaded": core is not None, "guard": core.fork_guard() if core else None}


def scenario_core_by_name() -> dict:
    """core imported by name, without petakit5d._ext.load's check: its own rule alone"""
    import importlib

    core = importlib.import_module("petakit5d._ext.core")
    return {"guard": core.fork_guard()}


# --- T4: public entry points in a fork pool -----------------------------------------------------

_T4: dict = {}


def _t4_calls() -> dict:
    from petakit5d import io
    from petakit5d.decon.rl import lucy
    from petakit5d.deskew_rotate.volume import deskew_volume
    from petakit5d.sim.recon import sim_recon_volume

    n = _T4["threads"]
    calls = {
        "deskew_volume": lambda: deskew_volume(_T4["raw"], 32.45, 0.3, 0.108),
        "lucy_native": lambda: (
            lucy(_T4["img"], _T4["psf"], 2, threads=n, backend="permissive", layout="native").decon
        ),
        "read_zarr_matlab": lambda: io.read_zarr(ARGS["zarr_matlab"], num_threads=n),
    }
    calls["sim_psf_to_otf"] = lambda: _sim_otf(n)
    calls["sim_recon_volume"] = lambda: sim_recon_volume(
        _T4["sim_raw"], _T4["sim_otf"], use_gpu=False, num_threads=n, fft_backend="permissive"
    )
    if ARGS["shared"]:  # (cpp-tiff's regions are guarded where it shares the modules' runtime)
        calls["read_tiff"] = lambda: io.read_tiff(ARGS["tiff"], num_threads=n)
    return calls


def _sim_otf(n: int):
    from petakit5d.sim.otf import sim_psf_to_otf

    return sim_psf_to_otf(
        _T4["sim_psf"],
        use_gpu=False,
        gpu_precision="single",
        num_threads=n,
        fft_backend="permissive",
    )


def _t4_task(name: str) -> str:
    return digest(_t4_calls()[name]())


def scenario_pool() -> dict:
    import multiprocessing as mp

    import numpy as np

    from petakit5d.core.threads import available_cpus

    n = available_cpus()
    if n < 2:
        return {"skip": f"{n} CPU here: deskew_volume runs on one thread"}
    _T4.update(
        threads=n,
        raw=_volume((12, 40, 36), "uint16", 4093),
        img=_volume((14, 40, 36)) + np.float32(10),
        psf=_volume((7, 9, 9), mod=13) + np.float32(1),
    )
    from petakit5d.sim import synthetic

    beads = [(2.5, 8.2, 7.1, 900.0), (4.0, 17.3, 21.6, 1400.0), (6.2, 25.4, 9.8, 1100.0)]
    _T4.update(
        sim_psf=synthetic.phase_psf((11, 32, 30)),
        sim_raw=synthetic.phase_stack((10, 36, 32), beads),
    )
    _T4["sim_otf"] = _sim_otf(n)
    parent = {name: digest(f()) for name, f in _t4_calls().items()}
    pool = mp.get_context("fork").Pool(2)
    try:
        got = pool.map_async(_t4_task, sorted(parent)).get(deadline())
        child = dict(zip(sorted(parent), got, strict=True))
    except mp.TimeoutError:
        child = {"hang": f"the pool's tasks did not end in {2 * deadline()} s"}
    finally:
        pool.terminate()
        pool.join()
    return {"parent": parent, "child": child}


# --- T5, T9: threads and forks ------------------------------------------------------------------


def scenario_threads() -> dict:
    from petakit5d import _ext, io

    core = _ext.load("core")
    pt = core.parallel_threads
    fftm = _ext.load("fft")
    x = _volume((16, 24, 20))
    out: dict = {}

    # a fork made by another thread, after its own region
    got: list = []

    def other() -> None:
        got.append([pt(4), in_child(lambda: [pt(2), pt(4)])])

    t = threading.Thread(target=other)
    t.start()
    t.join(deadline())
    out["other_thread"] = got[0] if got else "the thread did not end"
    settle()

    # forks while another thread runs kernels, reads and transforms
    want = digest(io.read_zarr(ARGS["zarr_matlab"], num_threads=4))
    stop = threading.Event()
    errors: list[str] = []
    rounds = [0]

    def busy() -> None:
        try:
            while not stop.is_set():
                pt(4)
                if digest(io.read_zarr(ARGS["zarr_matlab"], num_threads=4)) != want:
                    errors.append("a read in the parent differs")
                fftm.native_forward(x, 2)
                rounds[0] += 1
        except BaseException as e:  # noqa: BLE001
            errors.append(f"{type(e).__name__}: {e}")

    t = threading.Thread(target=busy)
    t.start()
    forks = []
    try:
        for _ in range(30):
            if sum("hang" in r for r in forks) >= 3:
                break
            pt(4)
            forks.append(
                in_child(
                    lambda: [
                        pt(2),
                        digest(io.read_zarr(ARGS["zarr_matlab"], num_threads=2)) == want,
                        fftm.native_forward(x, 2).tobytes() == fftm.native_forward(x, 1).tobytes(),
                    ]
                )
            )
    finally:
        stop.set()
        t.join(deadline())
    out["busy"] = {"forks": forks, "errors": errors, "rounds": rounds[0], "ended": not t.is_alive()}
    settle()

    # a child that computes and forks a grandchild
    # (the child waits for its grandchild's deadline: it gets twice the time)
    out["grandchild"] = in_child(lambda: [pt(4), in_child(lambda: [pt(2), pt(4)])], 2 * deadline())

    # the guard's count of releases (T9)
    g0 = core.fork_guard()
    warm = pt(4)
    in_child(lambda: 0)
    g1 = core.fork_guard()
    out["guard"] = {"before": g0, "after": g1, "warm": warm}
    return out


def scenario_thread_exit_fork() -> dict:
    """T5e: forks right after a thread that ran a region of 8 threads ended (its team's workers
    end on their own then, unwinding through the loader's lock); each child makes a team and
    forks a grandchild, whose release unwinds its own workers: a copy of the loader's lock held
    at the first fork would hang it"""
    from petakit5d import _ext

    pt = _ext.load("core").parallel_threads
    rounds = []
    for _ in range(int(ARGS.get("rounds", 150))):
        t = threading.Thread(target=pt, args=(8,))
        t.start()
        t.join(deadline())
        r = in_child(lambda: [pt(4), in_child(lambda: pt(2), ROUND_LIMIT)], 2 * ROUND_LIMIT)
        rounds.append(r)
        if sum("hang" in json.dumps(x) for x in rounds) >= MAX_HUNG_ROUNDS:
            break
    return {"rounds": rounds}


def scenario_dl_callback() -> dict:
    """forks while another thread is inside the loader's ``dl_iterate_phdr`` with a Python
    callback (as threadpoolctl scans the loaded libraries): that thread holds the loader's lock
    and needs the interpreter lock for each callback, which the forking thread holds; the fork
    must not wait for the loader's lock"""
    import ctypes

    from petakit5d import _ext

    pt = _ext.load("core").parallel_threads  # (the guard's handler runs at each fork)
    libc = ctypes.CDLL(None)
    cb_type = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
    seen = [0]

    @cb_type
    def callback(info, size, data):
        seen[0] += 1
        return 0

    stop = threading.Event()
    scans = [0]

    def scan() -> None:
        while not stop.is_set():
            libc.dl_iterate_phdr(callback, None)
            scans[0] += 1

    t = threading.Thread(target=scan)
    t.start()
    forks = []
    t0 = time.monotonic()
    try:
        for _ in range(int(ARGS.get("forks", 200))):
            pt(4)
            forks.append(in_child(lambda: 0, watchdog=False))
            if sum("hang" in r for r in forks) >= 3:
                break
    finally:
        stop.set()
        t.join(deadline())
    return {"forks": forks, "scans": scans[0], "seconds": time.monotonic() - t0}


def scenario_c_fork() -> dict:
    """forks made in C (no Python hook runs: the prepare handler releases the team), from the
    main thread with a team of 4; each child runs a region of 2 and ends"""
    import ctypes

    from petakit5d import _ext

    pt = _ext.load("core").parallel_threads
    libc = ctypes.PyDLL(None)  # (the call keeps the interpreter lock: the child has it)
    out = []
    for _ in range(int(ARGS.get("forks", 20))):
        warm = pt(4)
        pid = libc.fork()
        if pid == 0:
            os._exit(0 if pt(2) == 2 else 3)
        end = time.monotonic() + deadline()
        while True:
            done, status = os.waitpid(pid, os.WNOHANG)
            if done:
                out.append([warm, os.waitstatus_to_exitcode(status)])
                break
            if time.monotonic() > end:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
                out.append([warm, "hang"])
                break
            time.sleep(0.002)
        if sum(x[1] == "hang" for x in out) >= 3:
            break
    return {"forks": out}


def scenario_handoff() -> dict:
    """T5f: a thread runs a region of 8, says so, keeps the interpreter lock busy for 5.5 to
    7.5 ms (past the 5 ms switch interval) and ends; the main thread forks as soon as it is told,
    so the thread's exit hands the interpreter lock back around the fork while its team ends.
    Each child makes a team and forks a grandchild"""
    import random

    from petakit5d import _ext

    pt = _ext.load("core").parallel_threads
    rng = random.Random(int(ARGS.get("seed", 1)))
    rounds = []
    for _ in range(int(ARGS.get("rounds", 150))):
        told = threading.Event()

        def worker(d: float, ev=told) -> None:
            pt(8)
            ev.set()
            end = time.perf_counter() + d
            while time.perf_counter() < end:
                pass

        t = threading.Thread(target=worker, args=(rng.uniform(0.0055, 0.0075),))
        t.start()
        told.wait(deadline())
        rounds.append(
            in_child(lambda: [pt(4), in_child(lambda: pt(2), ROUND_LIMIT)], 2 * ROUND_LIMIT)
        )
        t.join(deadline())
        if sum("hang" in json.dumps(x) for x in rounds) >= MAX_HUNG_ROUNDS:
            break
    return {"rounds": rounds}


def scenario_hook_cases() -> dict:
    """the forking thread makes a team after the package's hook released it: (a) another
    before-fork hook, run after the package's, runs a region; (b) os.forkpty() fails before the
    fork (no file descriptor left), then a region and a fork made in C. The prepare handler
    releases in both"""
    import ctypes
    import resource

    os.register_at_fork(before=lambda: sys.modules["petakit5d._ext.core"].parallel_threads(4))
    from petakit5d import _ext  # (its hook registered after the one above: it runs first)

    pt = _ext.load("core").parallel_threads
    other_hook = [in_child(lambda: pt(2)) for _ in range(3)]
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (len(os.listdir("/proc/self/fd")), hard))
    try:
        if os.forkpty()[0] == 0:
            os._exit(0)
        pty = "forked"
    except OSError as e:
        pty = f"failed: {e.errno}"
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    if pty == "forked":
        return {"other_hook": other_hook, "pty": pty}
    pt(4)
    pid = ctypes.PyDLL(None).fork()
    if pid == 0:
        os._exit(0 if pt(2) == 2 else 3)
    end, status = time.monotonic() + deadline(), None
    while time.monotonic() < end:
        done, st = os.waitpid(pid, os.WNOHANG)
        if done:
            status = os.waitstatus_to_exitcode(st)
            break
        time.sleep(0.002)
    else:
        os.kill(pid, signal.SIGKILL)
        os.waitpid(pid, 0)
        status = "hang"
    return {"other_hook": other_hook, "pty": pty, "c_fork_after": status}


# --- T6: the planner lock -----------------------------------------------------------------------


def scenario_planner() -> dict:
    from petakit5d import _ext

    fftm = _ext.load("fft")
    r, w = os.pipe()
    errors: list[str] = []

    def hold() -> None:
        try:
            fftm._fft_hold_planner(int(ARGS.get("hold_ms", 2000)), w)
        except BaseException as e:  # noqa: BLE001
            errors.append(f"{type(e).__name__}: {e}")
            os.write(w, b"x")

    t = threading.Thread(target=hold)
    t.start()
    os.read(r, 1)  # the planner lock is held now
    t0 = time.monotonic()
    child = in_child(lambda: fftm._fft_cached_plan(0, 1, 0, 7001, 4) != 0)
    waited = time.monotonic() - t0
    t.join(deadline())
    return {"child": child, "errors": errors, "fork_and_child_seconds": waited}


# --- T7: pocketfft's pool -----------------------------------------------------------------------


def scenario_pocketfft() -> dict:
    from petakit5d import _ext

    fftm = _ext.load("fft")
    x = _volume((24, 32, 40))
    want = fftm.native_forward(x, 1).tobytes()
    before = threads_now()
    two = fftm.native_forward(x, 2).tobytes() == want
    with_pool = threads_now()
    child_threads = in_child(threads_now, watchdog=False)
    after_fork = threads_now()
    again = fftm.native_forward(x, 2).tobytes() == want
    after_transform = threads_now()
    child_bits = in_child(
        lambda: [fftm.native_forward(x, 2).tobytes() == want, threads_now()], watchdog=False
    )

    stop = threading.Event()
    errors: list[str] = []
    counts = [0, 0]

    def busy(i: int) -> None:
        try:
            while not stop.is_set():
                if fftm.native_forward(x, 2).tobytes() != want:
                    errors.append("other bits")
                counts[i] += 1
        except BaseException as e:  # noqa: BLE001
            errors.append(f"{type(e).__name__}: {e}")

    ts = [threading.Thread(target=busy, args=(i,)) for i in range(2)]
    for t in ts:
        t.start()
    forks = []
    try:
        for _ in range(100):
            if sum("hang" in r for r in forks) >= 3:
                break
            forks.append(in_child(lambda: fftm.native_forward(x, 2).tobytes() == want))
    finally:
        stop.set()
        for t in ts:
            t.join(deadline())
    return {
        "threads": {
            "before": before,
            "with_pool": with_pool,
            "child": child_threads,
            "after_fork": after_fork,
            "after_transform": after_transform,
        },
        "two_threads": two,
        "again": again,
        "child_bits": child_bits,
        "busy": {"forks": forks, "errors": errors, "transforms": counts},
    }


def scenario_normal_exit() -> dict:
    """children that end through the interpreter's exit, after the parent transformed in two
    module copies (fft, decon): one that runs no transform (its copies of the pools are empty
    ones, which the static destructors end), one that transforms on 4 threads in both"""
    import _kernel_cases as kc

    from petakit5d import _ext

    fftm = _ext.load("fft")
    x = _volume((16, 24, 20))
    want = fftm.native_forward(x, 1).tobytes()
    fftm.native_forward(x, 4)
    case = kc.digest(kc.run("decon.otf_and_rl"))
    idle = in_child(lambda: True, normal_exit=True)
    busy = in_child(
        lambda: [
            fftm.native_forward(x, 4).tobytes() == want,
            kc.digest(kc.run("decon.otf_and_rl")) == case,
        ],
        normal_exit=True,
    )
    return {"idle": idle, "busy": busy}


def _start_fails(fftm, x, want: bytes, retry: bool) -> dict:
    """a transform on 4 threads while no thread can start (RLIMIT_NPROC 1), then, with the
    limit back, another one if ``retry``"""
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NPROC)
    try:
        resource.setrlimit(resource.RLIMIT_NPROC, (1, hard))
    except (ValueError, OSError) as e:
        return {"failed": None, "why": f"RLIMIT_NPROC can't be lowered here: {e}"}
    try:
        fftm.native_forward(x, 4)
        failed = None
    except RuntimeError as e:
        failed = str(e)
    finally:
        resource.setrlimit(resource.RLIMIT_NPROC, (soft, hard))
    out = {"failed": failed}
    if retry:
        out["retry"] = fftm.native_forward(x, 4).tobytes() == want
    return out


def scenario_pool_start_fails() -> dict:
    """a forked child whose new pocketfft pool can't start its threads: the transform raises,
    a later one works, and the child's normal exit ends cleanly"""
    from petakit5d import _ext

    fftm = _ext.load("fft")
    x = _volume((16, 24, 20))
    want = fftm.native_forward(x, 1).tobytes()
    fftm.native_forward(x, 4)
    return {
        "exit_after_failure": in_child(
            lambda: _start_fails(fftm, x, want, False), normal_exit=True
        ),
        "retry": in_child(lambda: _start_fails(fftm, x, want, True), normal_exit=True),
    }


# --- T8: a process forked before the package was imported ---------------------------------------


def _import_then_compute() -> dict:
    """(the child of T8b, the worker of T8c) the package, then cpp-zarr's regions (the runtime
    before core), core, a region of 4 and a fork"""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        import petakit5d  # noqa: F401

        start = list(petakit5d._FORK_START[1])
        import cppzarr

        cppzarr.read_zarr(ARGS["zarr"], num_threads=4)
        from petakit5d import _ext

        core = _ext.load("core")
    pt = core.parallel_threads
    return {
        "libgomp_at_import": start,
        "identifiers": [getattr(w.message, "identifier", "") for w in rec],
        "guard": core.fork_guard(),
        "p4": pt(4),
        "grandchild": in_child(lambda: [pt(2), pt(4)]),
    }


def scenario_stale_parent_team() -> dict:
    """T8a: cpp-zarr's regions on the first thread, no package; the child imports it"""
    import cppzarr

    cppzarr.read_zarr(ARGS["zarr"], num_threads=4)

    def child() -> dict:
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            from petakit5d import _ext

            core = _ext.load("core")
            _ext.load("io")
        pt = core.parallel_threads
        g = core.fork_guard()
        # a fork from the first thread: its team kept, and the grandchild's first thread stale
        grandchild = in_child(lambda: core.fork_guard()["stale"])
        other: list = []
        t = threading.Thread(target=lambda: other.append(pt(2)))
        t.start()
        t.join(deadline())
        return {
            "identifiers": [getattr(w.message, "identifier", "") for w in rec],
            "guard": g,
            "grandchild": grandchild,
            "skipped": core.fork_guard()["skipped"] - g["skipped"],
            "one_thread": pt(1),
            "other_thread": other,
        }

    return {"child": in_child(child, 2 * deadline())}


def scenario_stale_own_runtime() -> dict:
    """T8d: nothing loaded before the fork; the child loads cpp-zarr's runtime and runs its
    regions first, then imports the package: no team came with the fork (the parent maps no
    runtime), so no stale mark, and a fork from its first thread is guarded"""

    def child() -> dict:
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            import cppzarr

            cppzarr.read_zarr(ARGS["zarr"], num_threads=4)
            import petakit5d

            start = list(petakit5d._FORK_START[1])
            from petakit5d import _ext

            core = _ext.load("core")
        pt = core.parallel_threads
        return {
            "libgomp_at_import": start,
            "identifiers": [getattr(w.message, "identifier", "") for w in rec],
            "guard": core.fork_guard(),
            "p4": pt(4),
            "grandchild": in_child(lambda: [pt(2), pt(4)]),
        }

    return {"mapped_before": libgomp_mapped(), "child": in_child(child, 2 * deadline())}


def scenario_stale_fresh() -> dict:
    """T8b: nothing loaded before the fork"""
    return {
        "mapped_before": libgomp_mapped(),
        "child": in_child(_import_then_compute, 2 * deadline()),
    }


def _forkserver_worker(args: dict, conn) -> None:
    ARGS.update(args)
    try:
        res = {"mapped_at_start": libgomp_mapped(), **_import_then_compute()}
    except BaseException as e:  # noqa: BLE001
        res = {"error": f"{type(e).__name__}: {e}"}
    conn.send(res)


def scenario_stale_forkserver() -> dict:
    """T8c: the same in a process of the forkserver start method (a pool's worker is one; a
    Process here, so that one out of time is killed at once)"""
    import multiprocessing as mp

    ctx = mp.get_context("forkserver")
    r, w = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_forkserver_worker, args=(ARGS, w))
    p.start()
    try:
        if r.poll(2 * deadline()):
            worker = r.recv()
        else:
            worker = {"hang": f"the forkserver worker did not end in {2 * deadline()} s"}
    finally:
        p.kill()
        p.join(10)
    return {"worker": worker}


SCENARIOS = {
    "cases": scenario_cases,
    "orders_io_first": scenario_orders_io_first,
    "orders_other_group_first": scenario_orders_other_group_first,
    "core_by_name": scenario_core_by_name,
    "pool": scenario_pool,
    "threads": scenario_threads,
    "planner": scenario_planner,
    "thread_exit_fork": scenario_thread_exit_fork,
    "dl_callback": scenario_dl_callback,
    "c_fork": scenario_c_fork,
    "handoff": scenario_handoff,
    "hook_cases": scenario_hook_cases,
    "pocketfft": scenario_pocketfft,
    "stale_parent_team": scenario_stale_parent_team,
    "stale_fresh": scenario_stale_fresh,
    "stale_own_runtime": scenario_stale_own_runtime,
    "normal_exit": scenario_normal_exit,
    "pool_start_fails": scenario_pool_start_fails,
    "stale_forkserver": scenario_stale_forkserver,
}

if __name__ == "__main__":
    ARGS.update(json.loads(sys.argv[2]))
    result = SCENARIOS[sys.argv[1]]()
    print("PROBE " + json.dumps(result, default=str), flush=True)
    # (no exit handlers: a pool or a forkserver whose workers were killed has nothing to wait for)
    os._exit(0)
