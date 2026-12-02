"""Forked children and the C++ modules (docs/decisions/0012-fork.md).

A child made by ``fork()`` has only the forking thread. Three things of the modules hung there:
GNU libgomp's team of the forking thread (Linux; every OpenMP kernel, and cpp-tiff's calls),
pocketfft's own thread pool (the native half spectra; all POSIX systems) and the FFT planner lock
when another thread held it at the fork. The guards: core's handler releases the forking thread's
team before a fork (loaded before every fork by the package's hook, and before any other group by
``petakit5d._ext.load``), a fork waits for pocketfft's transforms in flight and a child makes its
own pool (the parent keeps its), and the planner lock is held across the fork.

The forking happens in a probe process (_fork_probe.py), started in a session of its own and
killed with what it started; inside it every child has a deadline (60 s, or 50 times the parent's
time for the same work; PETAKIT5D_TEST_FORK_DEADLINE lowers it for mutation runs) and is killed
after it, its innermost Python frame reported. No test here can hang.
"""

import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
PROBE = HERE / "_fork_probe.py"
LINUX = sys.platform.startswith("linux")
DEADLINE = float(os.environ.get("PETAKIT5D_TEST_FORK_DEADLINE", "60"))

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork on this platform")


def digest(a) -> str:
    # (as _fork_probe.digest)
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(f"{a.dtype.str}{a.shape}".encode())
    h.update(a.tobytes())
    return h.hexdigest()[:24]


def probe(scenario: str, files: dict, timeout: float) -> dict:
    """run a scenario of _fork_probe.py; its result"""
    args = {"deadline": DEADLINE, **files}
    # (its output to files, not pipes: a process it leaves behind, such as a forkserver, would
    # hold a pipe open after the probe ended)
    with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        p = subprocess.Popen(
            [sys.executable, str(PROBE), scenario, json.dumps(args)],
            stdout=out,
            stderr=err,
            text=True,
            start_new_session=True,
        )
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pass
        finally:
            # (the probe if out of time, and whatever is left of its children and grandchildren)
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            p.wait()
        out.seek(0)
        err.seek(0)
        text, errors = out.read(), err.read()
    if p.returncode == -signal.SIGKILL and "PROBE " not in text:
        pytest.fail(f"the probe '{scenario}' did not end in {timeout:.0f} s: {errors[-3000:]}")
    lines = [ln for ln in text.splitlines() if ln.startswith("PROBE ")]
    assert p.returncode == 0 and lines, f"probe '{scenario}' failed: {text[-3000:]}{errors[-3000:]}"
    return json.loads(lines[-1][len("PROBE ") :])


def _shared_runtime() -> bool:
    """whether the modules share the I/O packages' libgomp (the guard then covers cpp-tiff)"""
    from petakit5d._ext import load

    return load("core").build_info()["openmp_shared"] not in ("", "off")


def _guard() -> dict:
    from petakit5d._ext import load

    return load("core").fork_guard()


def _skip_unguarded() -> None:
    g = _guard()
    if g["needed"] and not g["built"]:
        pytest.skip("the OpenMP runtime has no omp_pause_resource_all: forked children unguarded")


@pytest.fixture(scope="module")
def files(tmp_path_factory) -> dict:
    """a native and a MATLAB-layout zarr array and a tiff file, the digests of the port's reads,
    and a folder for the children's results"""
    from petakit5d import io
    from petakit5d.testing import synth

    work = tmp_path_factory.mktemp("fork")
    vol = ((np.arange(24 * 136 * 168, dtype=np.int64) * 7919) % 65521).astype(np.uint16)
    vol = vol.reshape(24, 136, 168)
    f = {
        "work": str(work / "children"),
        "zarr": str(work / "native.zarr"),
        "zarr_matlab": str(work / "matlab.zarr"),
        "tiff": str(work / "vol.tif"),
    }
    os.makedirs(f["work"])
    synth.write_zarr(f["zarr"], vol, (12, 68, 84), "native")
    synth.write_zarr(f["zarr_matlab"], vol, (12, 68, 84), "matlab")
    io.write_tiff(vol, f["tiff"], num_threads=1)
    f["want"] = digest(vol)
    assert digest(io.read_zarr(f["zarr_matlab"], num_threads=1)) == f["want"]
    assert digest(io.read_tiff(f["tiff"], num_threads=1)) == f["want"]
    f["shared"] = LINUX and _shared_runtime()
    return f


def _hangs(results: dict) -> dict:
    return {k: v["hang"] for k, v in results.items() if isinstance(v, dict) and "hang" in v}


# --- T1, T2 -------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cases(files) -> dict:
    _skip_unguarded()
    r = probe("cases", files, timeout=6 * DEADLINE + 600)
    if "skip" in r:
        pytest.skip(r["skip"])
    return r


def test_every_kernel_case_gives_the_parents_bits_in_a_forked_child(cases):
    """each case (every binding of every module) in its own child, forked right after the parent
    ran it, with a team of all the CPUs on the forking thread and the case's pools running"""
    assert cases["warm"], "the parent's regions did not get the threads asked for"
    hung = _hangs(cases["children"])
    assert not hung, f"{len(hung)} cases hung in a forked child (stopped at 3): {hung}"
    assert sorted(cases["children"]) == cases["cases"]
    wrong = {n: r for n, r in cases["children"].items() if r.get("result") != cases["first"][n]}
    assert not wrong, f"cases whose child differs from the parent: {wrong}"
    assert cases["child_counts"] == {"result": [2, 3, 4]}, "a child's regions are cut short"


def test_the_parent_computes_as_before_after_its_forks(cases):
    # (first: the cases run before the forks, all of them unless 3 children hung)
    assert cases["first"] and {n: cases["again"][n] for n in cases["first"]} == cases["first"]
    assert cases["parent_counts"] == cases["cpus"]
    assert cases["parent_fft"], "the parent's native FFT on 2 threads"


# --- T3 -----------------------------------------------------------------------------------------


def test_a_fork_after_only_the_io_packages_regions(files):
    """the package imported, but no module of it loaded, after cpp-zarr's and cpp-tiff's regions
    on the forking thread: the hook loads core before the fork (cpp-tiff's calls in the child
    only where it shares the modules' runtime: Linux)"""
    _skip_unguarded()
    r = probe("orders_io_first", files, timeout=2 * DEADLINE + 120)
    assert r["ext_before_fork"] == []
    child = r["child"]
    assert "result" in child, child
    got = child["result"]
    assert got["pt2"] == 2
    assert got["read_zarr_matlab"] == files["want"]
    if not files["shared"]:
        pytest.skip(
            "cpp-tiff's OpenMP runtime is not the modules' here: the guard covers only theirs"
        )
    assert got["read_tiff"] == files["want"]
    assert got["write_tiff"] == files["want"]


def test_load_loads_core_first(files):
    r = probe("orders_other_group_first", {**files, "group": "io"}, timeout=120)
    assert r["core_loaded"]
    g = r["guard"]
    assert g["installed"] == g["built"]
    if g["needed"] and not g["built"]:
        pytest.skip("the OpenMP runtime has no omp_pause_resource_all")
    assert g["installed"] or not g["needed"]
    assert not g["stale"]


def test_core_marks_no_thread_stale_in_a_process_that_was_not_forked(files):
    """core's own rule (PF_FORKNOEXEC), before the package's check could clear a mark"""
    g = probe("core_by_name", files, timeout=120)["guard"]
    assert g["installed"] == g["built"]
    assert not g["stale"]


# --- T4 -----------------------------------------------------------------------------------------


def test_public_functions_in_a_fork_pool(files):
    """deskew_volume, an RL deconvolution in the native layout, SIM's OTF and reconstruction, and
    the tiff and MATLAB-layout zarr reads, each run by the parent on all its CPUs, then in
    multiprocessing's fork pool"""
    _skip_unguarded()
    r = probe("pool", files, timeout=2 * DEADLINE + 300)
    if "skip" in r:
        pytest.skip(r["skip"])
    assert r["child"] == r["parent"]
    assert r["parent"]["read_zarr_matlab"] == files["want"]
    assert ("read_tiff" in r["parent"]) == files["shared"]


# --- T5, T9 -------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def threads(files) -> dict:
    _skip_unguarded()
    return probe("threads", files, timeout=6 * DEADLINE + 300)


def test_a_fork_by_another_thread(threads):
    assert threads["other_thread"] == [4, {"result": [2, 4]}]


def test_forks_while_another_thread_computes(threads):
    busy = threads["busy"]
    assert busy["ended"] and busy["errors"] == []
    assert busy["rounds"] > 0, "the other thread computed nothing"
    bad = [r for r in busy["forks"] if r != {"result": [2, True, True]}]
    assert not bad, f"{len(bad)} of {len(busy['forks'])} children (stopped at 3 hung): {bad[:3]}"
    assert len(busy["forks"]) == 30


def test_a_child_that_computes_and_forks(threads):
    assert threads["grandchild"] == {"result": [4, {"result": [2, 4]}]}


# T5e and the hand-off exercise a race the package narrows but can't close where the unwinder
# takes the loader's lock (decision 0012): a few of their 150 rounds can hang on a correct build.
# Measured on the cluster (Rocky 8, a c24 node, 8 CPUs, a test-suite subset looping beside them,
# 40 runs each): T5e 8 hung rounds in 6,000 (at most 2 in a run), the hand-off 2 in 6,000 (at
# most 1); a build without the wait about the same (T5e 6, the hand-off 0); on idle CPUs 0 in
# 3,000 each, and without the wait a hang in 2 of 3 runs of 60. So under load these tests can't
# tell the wait from no wait. They hold a correct build to at most 4 hung rounds of 150 (at the
# loaded rate, 5 or more in about 3 of 10^6 runs) and catch what makes most rounds hang (no
# release, a release in the wrong place); a hung round costs at most 20 s (ROUND_LIMIT).
RESIDUAL_ROUNDS, RESIDUAL_HANGS_ALLOWED = 150, 4


def _check_residual_race(r: dict) -> None:
    rounds = r["rounds"]
    hung = [x for x in rounds if "hang" in json.dumps(x)]
    wrong = [x for x in rounds if x != {"result": [4, {"result": 2}]} and x not in hung]
    assert not wrong, f"{len(wrong)} of {len(rounds)} rounds gave other results: {wrong[:3]}"
    assert len(hung) <= RESIDUAL_HANGS_ALLOWED, (
        f"{len(hung)} of {len(rounds)} rounds hung (at most {RESIDUAL_HANGS_ALLOWED} allowed; "
        f"stopped at 5): {hung[:3]}"
    )
    assert len(rounds) == RESIDUAL_ROUNDS


def test_forks_right_after_a_thread_with_a_team_ended(files):
    """the ended thread's workers may hold the loader's lock at the fork (they unwind as they
    end); the prepare handler waits while the thread count changes, so that the child's own
    release later does not hang on a held copy. It can fail only where the unwinder takes that
    lock (glibc before 2.35, or a libgcc without _dl_find_object: the cluster's Rocky 8, not
    GitHub's Ubuntu runners), and it narrows the race, not closes it (decision 0012)"""
    _skip_unguarded()
    _check_residual_race(probe("thread_exit_fork", files, timeout=1200))


@pytest.mark.skipif(not LINUX, reason="dl_iterate_phdr through ctypes: glibc's")
def test_forks_while_another_thread_scans_the_loaded_libraries(files):
    """another thread inside dl_iterate_phdr with a Python callback (threadpoolctl's scan) holds
    the loader's lock and waits for the interpreter lock: the release, whose workers unwind
    through that lock, runs in the package's hook without the interpreter lock. It can fail only
    where the unwinder takes the loader's lock (the cluster's Rocky 8, not GitHub's Ubuntu
    runners)"""
    r = probe("dl_callback", files, timeout=3 * DEADLINE + 120)
    hung = [x for x in r["forks"] if x != {"result": 0}]
    assert not hung, f"{len(hung)} of {len(r['forks'])} forks (stopped at 3): {hung[:3]}"
    assert len(r["forks"]) == 200
    assert r["scans"] > 0, "the other thread scanned nothing"


def test_forks_while_an_ending_thread_hands_back_the_interpreter_lock(files):
    """a thread with a team ends while the main thread forks, its exit handing the interpreter
    lock back around the fork: the prepare handler, next to the clone, waits for its team to end.
    Like T5e it can fail only where the unwinder takes the loader's lock (the cluster's Rocky 8,
    not GitHub's Ubuntu runners)"""
    _skip_unguarded()
    _check_residual_race(probe("handoff", files, timeout=1200))


@pytest.mark.skipif(not LINUX, reason="glibc's forkpty, a fork through ctypes")
def test_a_team_made_after_the_packages_hook_is_released_too(files):
    _skip_unguarded()
    r = probe("hook_cases", files, timeout=4 * DEADLINE + 120)
    assert r["other_hook"] == [{"result": 2}] * 3
    if r["pty"] == "forked":
        pytest.skip("os.forkpty() did not fail with no file descriptor left")
    assert r["c_fork_after"] == 0


@pytest.mark.skipif(not LINUX, reason="a fork through ctypes: glibc's")
def test_forks_made_in_c(files):
    """no Python hook runs at a fork made in C: the prepare handler releases the team itself"""
    _skip_unguarded()
    r = probe("c_fork", files, timeout=4 * DEADLINE + 120)
    assert r["forks"] == [[4, 0]] * 20


def test_the_guard_counts_its_releases(threads):
    g = threads["guard"]
    if not g["after"]["built"]:
        pytest.skip("no team guard here (its runtime handles fork itself, or none is needed)")
    assert g["warm"] == 4
    assert g["after"]["released"] == g["before"]["released"] + 1


# --- T6 -----------------------------------------------------------------------------------------


def test_a_fork_while_another_thread_holds_the_planner_lock(files):
    """another thread holds the planner lock for 2 s; the fork right after must wait for it (else
    the test proves nothing), and the child gets a new plan"""
    r = probe("planner", files, timeout=2 * DEADLINE + 120)
    assert r["errors"] == []
    assert r["child"] == {"result": True}
    assert r["fork_and_child_seconds"] >= 0.2, "the fork came after the hold: nothing tested"


def test_forked_children_end_through_the_interpreters_exit(files):
    """the static destructors of the pocketfft pools in a child that ran no transform (an empty
    pool in place of the copy) and in one that made its own"""
    r = probe("normal_exit", files, timeout=3 * DEADLINE + 120)
    assert r["idle"] == {"result": True, "exit": 0}
    assert r["busy"] == {"result": [True, True], "exit": 0}


def test_a_child_whose_pool_threads_cannot_start(files):
    """no thread can start in the child (RLIMIT_NPROC 1): its 4-thread transform raises, one
    after the limit is back works, and the child exits cleanly either way"""
    if not LINUX:
        pytest.skip("RLIMIT_NPROC limits thread starts only on Linux (macOS: processes)")
    r = probe("pool_start_fails", files, timeout=3 * DEADLINE + 120)
    a, b = r["exit_after_failure"], r["retry"]
    if "result" in a and a["result"]["failed"] is None:
        pytest.skip(
            a["result"].get("why", "RLIMIT_NPROC not enforced here (root or CAP_SYS_RESOURCE)")
        )
    assert "result" in a and a["result"]["failed"], a
    assert a["exit"] == 0, f"the child's exit after the failure: {a['exit']}"
    assert b.get("result", {}).get("retry") is True, b
    assert b["exit"] == 0


# --- T7 -----------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pocketfft(files) -> dict:
    return probe("pocketfft", files, timeout=6 * DEADLINE + 300)


def test_pocketffts_pool_is_made_anew_in_a_child_that_needs_it(pocketfft):
    """the parent keeps its pool across the fork; a child that runs no transform starts no thread,
    and one that transforms on 2 threads makes a pool of its own"""
    assert pocketfft["two_threads"] and pocketfft["again"]
    t = pocketfft["threads"]
    bits = pocketfft["child_bits"]
    assert "result" in bits and bits["result"][0], bits
    if t["before"] is None:
        pytest.skip("no thread count here (/proc)")
    pool = t["with_pool"] - t["before"]
    assert pool > 0, "the pool's threads did not start"
    assert t["child"] == {"result": 1}, "a child that runs no transform starts no thread"
    # (OpenBLAS ends its own threads before a fork, and starts them when it needs them)
    assert t["after_transform"] == t["after_fork"], "the parent's pool was not kept"
    assert bits["result"][1] == 1 + pool, "the child's transform did not make a pool of its own"


def test_forks_while_two_threads_transform(pocketfft):
    busy = pocketfft["busy"]
    assert busy["errors"] == []
    assert min(busy["transforms"]) > 0
    bad = [r for r in busy["forks"] if r != {"result": True}]
    assert not bad, f"{len(bad)} of {len(busy['forks'])} children (stopped at 3 hung): {bad[:3]}"
    assert len(busy["forks"]) == 100


# --- T8 -----------------------------------------------------------------------------------------

_STALE = "petakit5d:core:forkedBeforeImport"


def _skip_without_guard_and_cppzarr() -> None:
    pytest.importorskip("cppzarr")
    if not LINUX:
        pytest.skip("the stale mark is Linux's (GNU libgomp)")
    g = _guard()
    if not g["built"]:
        pytest.skip("no team guard here")


def test_a_child_forked_before_the_import_keeps_the_parents_team(files):
    """cpp-zarr's regions ran on the first thread of a process that had not imported the package;
    its child imports it: the first thread's team is the parent's, never released (that would
    wait forever), and a warning says so once; kernels run on one thread and on other threads"""
    _skip_without_guard_and_cppzarr()
    if not files["shared"]:
        pytest.skip("two OpenMP runtimes: the modules' own has no team from cpp-zarr")
    r = probe("stale_parent_team", files, timeout=3 * DEADLINE + 120)
    child = r["child"]
    assert "result" in child, child
    got = child["result"]
    assert got["identifiers"].count(_STALE) == 1
    assert got["guard"]["stale"]
    assert got["grandchild"] == {"result": True}
    assert got["skipped"] == 1
    assert got["one_thread"] == 1
    assert got["other_thread"] == [2]


def _check_fresh(got: dict) -> None:
    assert got["libgomp_at_import"] == []
    assert _STALE not in got["identifiers"]
    assert not got["guard"]["stale"]
    assert got["p4"] == 4
    assert got["grandchild"] == {"result": [2, 4]}


def test_a_child_that_loaded_the_runtime_itself_is_not_stale(files):
    """the child loaded cpp-zarr's runtime and ran its regions before it imported the package,
    and its parent maps no runtime: no team came with the fork"""
    _skip_without_guard_and_cppzarr()
    r = probe("stale_own_runtime", files, timeout=3 * DEADLINE + 120)
    assert r["mapped_before"] == []
    assert "result" in r["child"], r["child"]
    got = r["child"]["result"]
    assert got["libgomp_at_import"] != []
    assert _STALE not in got["identifiers"]
    assert not got["guard"]["stale"]
    assert got["p4"] == 4
    assert got["grandchild"] == {"result": [2, 4]}


def test_a_child_that_imports_the_package_first_is_not_stale(files):
    _skip_without_guard_and_cppzarr()
    r = probe("stale_fresh", files, timeout=3 * DEADLINE + 120)
    assert r["mapped_before"] == []
    assert "result" in r["child"], r["child"]
    _check_fresh(r["child"]["result"])


def test_a_forkserver_worker_is_not_stale(files):
    _skip_without_guard_and_cppzarr()
    r = probe("stale_forkserver", files, timeout=3 * DEADLINE + 180)
    w = r["worker"]
    assert "hang" not in w, w
    assert w["mapped_at_start"] == []
    _check_fresh(w)
