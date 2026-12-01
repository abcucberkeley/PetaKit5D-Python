"""Arrays that zarr reads make (no ``out=``) stay the reader's own: a later read of another file or
of the same file, an earlier array dropped, reads on other threads, a batch, a C++ kernel, pickling
and a forked process pool never change a held array, and no two held arrays share memory.

On Linux, cpp-zarr 1.8 returns arrays of 4 MiB up to 32 MiB from mappings of its own, which it
takes back when an array is freed and hands out again for the next array of that size
(``CPPZARR_OUTPUTS``: ``auto``, the default, ``drop`` and ``keep`` use them; ``malloc`` does not).
The library reads the setting once per process, so each setting runs in a fresh process (the
probe at the end of this file), on arrays below, inside and above that range, through
``cppzarr.read_zarr`` and ``read_zarr_batch`` as the testing helpers call them, and through
``petakit5d.io.read_zarr`` (with its own ``np.empty`` output, and with the library's, the path
that turns a MATLAB-layout array's planes around in the library's array). Elsewhere the setting
does nothing, and one setting runs; the forked pool runs on Linux only."""

from __future__ import annotations

import functools
import json
import os
import signal
import subprocess
import sys

import numpy as np
import pytest

MIB = 1 << 20
# (shape (z, y, x), dtype, layout, sparse): below 4 MiB, inside 4-32 MiB, above 32 MiB
SPECS = {
    "small": ((12, 200, 344), "uint16", "native", False),  # 1.6 MiB
    "mid_a": ((40, 272, 336), "uint16", "native", False),  # 7.0 MiB
    "mid_b": ((40, 272, 336), "uint16", "native", False),  # the same size, other values
    "mid_f": ((24, 264, 328), "float32", "native", False),  # 7.9 MiB
    "mid_c": ((88, 280, 352), "uint16", "native", False),  # 16.5 MiB
    "mid_m": ((40, 272, 336), "uint16", "matlab", False),  # MATLAB's layout, 7.0 MiB
    "sparse": ((40, 272, 336), "uint16", "native", True),  # half of its chunks missing (zeros)
    "big": ((150, 296, 400), "uint16", "native", False),  # 33.9 MiB
}
BLOCK = (20, 136, 168)  # (z, y, x): every shape above is a whole number of blocks in z


def make(name: str) -> np.ndarray:
    """the values of a file: integer arithmetic only (the same bits everywhere), a plane at a
    time (small temporaries)"""
    shape, dtype, _, sparse = SPECS[name]
    seed = sorted(SPECS).index(name) + 1
    plane = shape[1] * shape[2]
    a = np.empty(shape, dtype=dtype)
    for z in range(shape[0]):
        i = np.arange(z * plane, (z + 1) * plane, dtype=np.uint32)
        # (uint32 products wrap around)
        v = ((i * np.uint32(2654435761) + np.uint32(seed * 40503)) >> np.uint32(7)) & 0xFFFF
        v = v.reshape(shape[1:])
        a[z] = v.astype(np.float32) + np.float32(seed) if dtype == "float32" else v
    if sparse:
        a[shape[0] // 2 :] = 0
    return a


@functools.cache
def content(name: str) -> np.ndarray:
    """the probe's expected values, made once and read-only"""
    a = make(name)
    a.flags.writeable = False
    return a


def write_files(work: str) -> None:
    from petakit5d import io
    from petakit5d.testing import synth

    for name, (shape, dtype, layout, sparse) in SPECS.items():
        p = os.path.join(work, name + ".zarr")
        a = make(name)
        if sparse:
            # only the first half in z is written: the other chunks have no files
            io.create_zarr(p, data_size=shape, block_size=BLOCK, dtype=dtype)
            h = shape[0] // 2
            io.write_zarr(a[:h], p, bbox=(0, 0, 0, h, shape[1], shape[2]))
        else:
            synth.write_zarr(p, a, BLOCK, layout)


# --- the probe (one process for each CPPZARR_OUTPUTS) ------------------------------------------


def _span(a: np.ndarray) -> tuple[int, int]:
    p = a.__array_interface__["data"][0]
    return p, p + a.nbytes


class _Held:
    """the arrays held, with their expected values; every check compares all of them and looks
    for two that share memory"""

    def __init__(self) -> None:
        self.items: list[tuple[str, np.ndarray, np.ndarray]] = []
        self.errors: list[str] = []

    def add(self, what: str, a: np.ndarray, want: np.ndarray) -> None:
        if a.shape != want.shape or a.dtype != want.dtype or not np.array_equal(a, want):
            self.errors.append(f"{what}: the read is not the file's values")
        self.items.append((what, a, want))

    def check(self, when: str) -> None:
        for what, a, want in self.items:
            if not np.array_equal(a, want):
                self.errors.append(f"{what} changed ({when})")
        spans = sorted((_span(a) + (what,)) for what, a, _ in self.items if a.nbytes)
        for (_, e0, w0), (s1, _, w1) in zip(spans, spans[1:], strict=False):
            if s1 < e0:
                self.errors.append(f"{w0} and {w1} share memory ({when})")

    def drop(self, k: int) -> None:
        del self.items[k]
        import gc

        gc.collect()


def _readers(work: str):
    import cppzarr

    from petakit5d import io
    from petakit5d.io import zarr as pz

    def path(name):
        return os.path.join(work, name + ".zarr")

    def direct(name):
        # (as testing.compare and testing.content read: the file's own layout)
        return np.asarray(cppzarr.read_zarr(path(name)))

    def port(name):
        return io.read_zarr(path(name), num_threads=2)

    def port_library(name):
        # read_zarr's path without its own np.empty output: the library's array, whose planes
        # are turned around in place for a MATLAB-layout file
        pz._ALLOC_EMPTY = False
        try:
            return io.read_zarr(path(name), num_threads=2)
        finally:
            pz._ALLOC_EMPTY = True

    return {"direct": direct, "port": port, "port_library": port_library}


def _want(name: str) -> np.ndarray:
    return content(name)


@functools.cache
def _want_direct(name: str) -> np.ndarray:
    a = content(name)
    if SPECS[name][2] == "matlab":
        from petakit5d.core.arrays import to_matlab

        a = np.asfortranarray(to_matlab(a))
        a.flags.writeable = False
    return a


def _expected(reader: str, name: str) -> np.ndarray:
    return _want_direct(name) if reader == "direct" else _want(name)


def _sequence(held: _Held, work: str, aligned: list[int], reused: list[int]) -> None:
    """reads, drops and writes in an order that has freed arrays' memory handed out again while
    other arrays of that size are held"""
    readers = _readers(work)
    rng = np.random.default_rng(7)
    names = sorted(SPECS)
    # the first arrays of a size are malloc's until one is freed: read each and drop it
    for n in names:
        a = readers["direct"](n)
        del a
    seen: set[int] = set()
    for step in range(40):
        r = ("direct", "port", "port_library")[step % 3]
        n = names[int(rng.integers(len(names)))]
        a = readers[r](n)
        p = _span(a)[0]
        if r != "port" and 4 * MIB <= a.nbytes < 32 * MIB and p % (2 * MIB) == 0:
            # (a mapping of the library's own; one seen before was handed out again)
            aligned.append(a.nbytes)
            if p in seen:
                reused.append(a.nbytes)
            seen.add(p)
        held.add(f"{r}:{n}#{step}", a, _expected(r, n))
        held.check(f"after read {step}")
        if len(held.items) > 5 or rng.random() < 0.3:
            held.drop(int(rng.integers(len(held.items))))
            held.check(f"after a drop at {step}")
        if step % 5 == 4:
            # the port writes into arrays it reads (in place); the next read of that file is the
            # file's again, and no other array changes
            what, a, want = held.items[int(rng.integers(len(held.items)))]
            if not a.flags.writeable:
                held.errors.append(f"{what} is not writeable")
                continue
            a[..., ::97] += a.dtype.type(1)
            want = want.copy()
            want[..., ::97] += want.dtype.type(1)
            held.items[[w for w, _, _ in held.items].index(what)] = (what, a, want)
            held.check(f"after a write at {step}")


def _threads(held: _Held, work: str) -> None:
    """four threads reading at once, each keeping its last two arrays"""
    import threading

    readers = _readers(work)
    names = [n for n in sorted(SPECS) if n != "big"]
    lock = threading.Lock()

    before = len(held.items)

    def run(t: int) -> None:
        own: list[tuple[str, np.ndarray, np.ndarray]] = []
        try:
            for k in range(8):
                r = ("direct", "port")[(t + k) % 2]
                n = names[(3 * t + k) % len(names)]
                a = readers[r](n)
                want = _expected(r, n)
                own.append((f"thread {t} {r}:{n}#{k}", a, want))
                if not np.array_equal(a, want):
                    with lock:
                        held.errors.append(f"thread {t}: {r}:{n} is not the file's values")
                if len(own) > 2:
                    own.pop(0)
                for what, b, w in own:
                    if not np.array_equal(b, w):
                        with lock:
                            held.errors.append(f"{what} changed on its thread")
        except BaseException as e:
            # (an exception would otherwise end the thread with a message on stderr only)
            with lock:
                held.errors.append(f"thread {t}: {type(e).__name__}: {e}")
        with lock:
            held.items.extend(own)

    ts = [threading.Thread(target=run, args=(t,)) for t in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if len(held.items) - before != 8:
        held.errors.append(f"the threads kept {len(held.items) - before} arrays, not 8")
    held.check("after the threads")


def _batch(held: _Held, work: str) -> None:
    import cppzarr

    names = ["mid_a", "mid_b", "mid_a", "mid_c", "small"]
    regions = [(os.path.join(work, n + ".zarr"), None, None) for n in names]
    for k in range(2):
        got = cppzarr.read_zarr_batch(regions, num_threads=4)
        for n, a in zip(names, got, strict=True):
            held.add(f"batch {k}:{n}", np.asarray(a), _want(n))
        held.check(f"after batch {k}")
        if k == 0:
            # one of the first batch's arrays freed before the second batch
            held.drop(len(held.items) - 3)


def _kernel_and_pickle(held: _Held, work: str) -> None:
    import pickle

    from petakit5d import _ext

    readers = _readers(work)
    if _ext.available("io"):
        a = readers["direct"]("mid_c")
        nz, ny, nx = a.shape
        _ext.load("io").transpose_pages_inplace(a.reshape(-1), nx, ny, nz, 2)
        held.add("kernel:mid_c", a.reshape(nz, nx, ny), np.swapaxes(_want("mid_c"), 1, 2))
        held.check("after the kernel")
    spans = [_span(a) for _, a, _ in held.items if a.nbytes]
    for what, a, want in held.items:
        b = pickle.loads(pickle.dumps(a, protocol=pickle.HIGHEST_PROTOCOL))
        s0, e0 = _span(b)
        if not np.array_equal(b, want) or any(s0 < e and s < e0 for s, e in spans):
            held.errors.append(f"pickled {what} is not its values in memory of its own")
        del b
    held.check("after pickling")


def _child(k: int) -> list[str]:
    """a forked pool's task: the inherited arrays, a write into one of them, new reads (of
    native arrays: a MATLAB-layout read runs the port's own OpenMP kernel, and GNU libgomp's
    parallel regions hang in a child forked after the parent ran one, cpp-zarr's included);
    the child compares its reads itself and returns its errors"""
    held, work = _FORK_STATE
    errors = []
    for what, a, want in held.items:
        if not np.array_equal(a, want):
            errors.append(f"child {k}: inherited {what} differs")
    held.items[k % len(held.items)][1][..., :3] = 0
    readers = _readers(work)
    for n in ("mid_a", "mid_c", "sparse", "big"):
        a = readers["port_library"](n)
        b = readers["port"](n)
        s0, e0 = _span(a)
        s1, e1 = _span(b)
        if not (np.array_equal(a, _want(n)) and np.array_equal(b, _want(n))):
            errors.append(f"child {k}: {n} is not the file's values")
        if s0 < e1 and s1 < e0:
            errors.append(f"child {k}: two reads of {n} share memory")
        del a, b
    return errors


_FORK_STATE: tuple = ()


def _fork_pool(held: _Held, work: str) -> None:
    import multiprocessing as mp

    global _FORK_STATE
    # (Linux only: the mappings are Linux's, and fork is unsafe on macOS)
    if not sys.platform.startswith("linux"):
        return
    _FORK_STATE = (held, work)
    # (one task per worker: each sees the arrays as the parent holds them)
    with mp.get_context("fork").Pool(2, maxtasksperchild=1) as pool:
        try:
            results = pool.map_async(_child, range(4)).get(timeout=120)
        except mp.TimeoutError:
            held.errors.append("the forked pool's tasks did not end in 120 s")
            return
    for errors in results:
        held.errors.extend(errors)
    held.check("after the forked pool")


def _peak_mb() -> dict:
    try:
        import resource
    except ImportError:
        return {}
    # (Linux reports kB; macOS bytes)
    k = 1 << 20 if sys.platform == "darwin" else 1 << 10
    return {
        "peak_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * k >> 20,
        "children_peak_mb": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * k >> 20,
    }


def _probe(work: str) -> dict:
    held = _Held()
    aligned: list[int] = []
    reused: list[int] = []
    _sequence(held, work, aligned, reused)
    _threads(held, work)
    _batch(held, work)
    _kernel_and_pickle(held, work)
    _fork_pool(held, work)
    return {
        "errors": held.errors,
        "aligned": len(aligned),
        "reused": len(reused),
        "held": len(held.items),
        **_peak_mb(),
    }


if __name__ == "__main__":
    print("PROBE " + json.dumps(_probe(sys.argv[1])))
    sys.exit(0)


# --- the tests -----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def files(tmp_path_factory) -> str:
    work = tmp_path_factory.mktemp("mappings")
    write_files(str(work))
    return str(work)


def _run(work: str, mode: str | None) -> dict:
    env = dict(os.environ)
    env.pop("CPPZARR_OUTPUTS", None)
    if mode is not None:
        env["CPPZARR_OUTPUTS"] = mode
    env.setdefault("OMP_NUM_THREADS", "4")
    # (run as __main__, so that the forked pool's workers find the probe's functions)
    code = "import runpy, sys; runpy.run_path(sys.argv.pop(1), run_name='__main__')"
    posix = os.name == "posix"
    # (a session of its own, so that a probe out of time goes with its pool's workers)
    p = subprocess.Popen(
        [sys.executable, "-c", code, __file__, work],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=posix,
    )
    try:
        out, err = p.communicate(timeout=180)
    except subprocess.TimeoutExpired:
        p.kill()
        out, err = p.communicate()
        pytest.fail(f"the probe did not end in 180 s: {err[-3000:]}")
    finally:
        if posix:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
    lines = [ln for ln in out.splitlines() if ln.startswith("PROBE ")]
    assert p.returncode == 0 and lines, out[-3000:] + err[-3000:]
    return json.loads(lines[-1][len("PROBE ") :])


LINUX = sys.platform.startswith("linux")
# (CPPZARR_OUTPUTS is Linux's: elsewhere every setting would run the same probe)
MODES = [None, "auto", "drop", "keep", "malloc"] if LINUX else [None]


@pytest.mark.slow
@pytest.mark.parametrize("mode", MODES)
def test_held_reads_stay_their_own(files, mode):
    res = _run(files, mode)
    assert res["errors"] == [], res
    if LINUX and mode in ("auto", "drop", "keep"):
        # (the library's mappings start on a 2 MiB boundary, malloc's blocks practically never
        # do: the sequence got arrays from the library's mappings, and ones handed out again)
        assert res["aligned"] > 0 and res["reused"] > 0, res
    if LINUX and mode == "malloc":
        assert res["aligned"] <= 1, res


def test_contents_differ():
    """the files' values differ from each other, so an array that took another's memory shows"""
    a, b = make("mid_a"), make("mid_b")
    assert a.shape == b.shape and not np.array_equal(a, b)
    assert (make("sparse")[SPECS["sparse"][0][0] // 2 :] == 0).all()
    sizes = {n: make(n).nbytes for n in SPECS}
    assert sizes["small"] < 4 * MIB <= sizes["mid_a"] and sizes["mid_c"] < 32 * MIB < sizes["big"]
