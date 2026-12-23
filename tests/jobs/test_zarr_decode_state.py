"""After a zarr decode error the package's reads stay right, and a job's process runs no other task
(parity row J8). In cpp-zarr 1.7.0 to 1.9.0 a blosc chunk with a damaged header leaves the damage
in the process: later reads of good arrays are wrong without an error."""

import json
import os
import re
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

import petakit5d
from petakit5d.core.threads import resolve_threads
from petakit5d.io import write_zarr
from petakit5d.io import zarr as Z
from petakit5d.jobs import exec as job_exec
from petakit5d.jobs import runner
from petakit5d.jobs.claims import Claims
from petakit5d.jobs.isolation import main as isolation_main
from petakit5d.jobs.local import run_on_pool
from petakit5d.jobs.runner import RUNNER, batch_keys
from petakit5d.jobs.tasks import Call, Task, run_record, task_record, write_call

SRC_ROOT = str(Path(petakit5d.__file__).resolve().parents[1])
AFFECTED = not Z._decode_mended()
TWO = resolve_threads(2)  # (one where the machine has one CPU)
TASKS = """
import os
import numpy as np
from petakit5d.io import read_zarr

def copy(src, out):
    a = read_zarr(src, num_threads=1)
    with open(out + "_tmp", "wb") as fh:
        np.save(fh, a)
    with open(out + ".pid", "w") as fh:
        fh.write(f"{os.getpid()} {id_of_process}")
    os.replace(out + "_tmp", out)

def catch(src, out):
    try:
        read_zarr(src, num_threads=1)
    except RuntimeError:
        open(out, "w").close()

import uuid
id_of_process = uuid.uuid4().hex
"""


@pytest.fixture
def data(tmp_path):
    """(the folder, its good array's values); good.zarr and bad.zarr"""
    ref = (np.random.default_rng(0).poisson(5, (8, 64, 64)) + np.arange(64)).astype(np.uint16)
    for name in ("good", "bad"):
        write_zarr(ref, tmp_path / f"{name}.zarr")
    (chunk,) = (p for p in (tmp_path / "bad.zarr").iterdir() if not p.name.startswith("."))
    raw = bytearray(chunk.read_bytes())
    raw[2] ^= 0x04  # (the flags of blosc's header)
    chunk.write_bytes(raw)
    (tmp_path / "ztasks.py").write_text(TASKS)
    return tmp_path, ref


def child(code, *args):
    r = subprocess.run(
        # (faulthandler: a crash says where)
        [sys.executable, "-X", "faulthandler", "-c", code, *map(str, args)],
        capture_output=True, text=True, timeout=120, env=dict(os.environ, PYTHONPATH=SRC_ROOT),
    )  # fmt: skip
    assert r.returncode == 0, r.stdout + r.stderr
    return json.loads(r.stdout.splitlines()[-1])


@pytest.mark.parametrize("through", ["cppzarr", "the package"])
def test_a_read_after_a_damaged_chunk(data, through):
    folder, ref = data
    np.save(folder / "ref.npy", ref)
    code = """if True:
        import json, sys, warnings
        import cppzarr, numpy as np
        from petakit5d.io import read_zarr, zarr
        d, read = sys.argv[1], cppzarr.read_zarr if sys.argv[2] == "cppzarr" else read_zarr
        ref = np.load(d + "/ref.npy")
        def wrong():
            return int((read(d + "/good.zarr", num_threads=1) != ref).sum())
        res = {"before": wrong(), "seen before": zarr.decode_error_seen(), "errors": []}
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            for _ in range(2):
                try:
                    read(d + "/bad.zarr", num_threads=1)
                except RuntimeError as err:
                    res["errors"].append(str(err))
        res |= {"after": wrong(), "seen": zarr.decode_error_seen(), "warnings": len(w)}
        print(json.dumps(res))"""
    r = child(code, folder, through)
    assert r["before"] == 0 and not r["seen before"]
    assert len(r["errors"]) == 2
    assert r["warnings"] == 0
    if through == "cppzarr":
        assert (r["after"] > 0) == AFFECTED, "does cpp-zarr still have the fault?"
    else:
        assert r["after"] == 0 and r["seen"] == AFFECTED


DECODE = "Decompression error. Error code: 0"


@pytest.mark.parametrize(
    ("text", "mended", "noted"),
    [
        (DECODE, False, True),
        (DECODE, True, False),
        ("Failed to read the zarr file (unsupported dtype or read error)", False, True),
        ("/a.zarr does not exist. No .zarray or zarr.json metadata file was found", False, False),
        # (the last error of a read with several threads: it can hide another chunk's decode error)
        ("The chunk file /a.zarr/0.0.0 could not be opened (Permission denied)", False, True),
        ("The chunk file /a/0.0.0 could not be read (no memory for its 9 bytes)", False, True),
        ("The shard /a/c/0 could not be read (it may be damaged, or not match ...)", False, True),
        ("The chunk /a/c/0 does not match its checksum (it may be damaged)", False, True),
        ("Read error: std::bad_alloc", False, True),
        ("out has data type float32, not the array's uint16", False, False),
        ("GPU: Not enough GPU memory for this read (9 MiB more needed)", False, False),
    ],
)
def test_which_errors_are_noted(monkeypatch, text, mended, noted):
    import cppzarr

    released = []

    def fail(*a, **k):
        raise RuntimeError(text)

    monkeypatch.setattr(cppzarr, "read_zarr", fail)
    monkeypatch.setattr(cppzarr, "release_buffers", lambda: released.append(1))
    monkeypatch.setattr(Z, "_decode_mended", lambda: mended)
    # (the caller gets cpp-zarr's error, also where warnings are errors)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for k in range(1, 3):
            with pytest.raises(RuntimeError) as err:
                Z._czarr_read("a.zarr")
            assert str(err.value) == text and type(err.value) is RuntimeError
            # (mended at once: no other read runs)
            assert len(released) == k * noted and not Z._suspect
    assert Z.decode_error_seen() is noted


@pytest.mark.parametrize("what", ["read", "write"])
def test_a_chunk_that_cant_be_opened(data, what):
    # (cpp-zarr's own errors, with whatever text its version gives them: a folder where a chunk is.
    # A read's may hide a decode error of another chunk; a write leaves no damage)
    folder, ref = data
    good = folder / "good.zarr"
    (chunk,) = (p for p in good.iterdir() if not p.name.startswith("."))
    chunk.unlink()
    chunk.mkdir()
    (chunk / "in it").write_text("so that it can't be replaced")
    with pytest.raises(RuntimeError):
        if what == "read":
            petakit5d.io.read_zarr(good)
        else:
            write_zarr(ref, good, bbox=(0, 0, 0, *ref.shape), create=False)
    assert Z.decode_error_seen() is (what == "read" and AFFECTED) and not Z._suspect


@pytest.mark.parametrize("first", ["read", "write"])
def test_the_first_decode_of_a_process_has_one_thread(data, monkeypatch, first):
    # (Apple silicon with cpp-zarr below 1.10.0: several threads can crash there)
    import cppzarr

    folder, ref = data
    calls, read = [], cppzarr.read_zarr

    def spy(path, *args, **kw):
        calls.append((Path(path).name, kw.get("num_threads")))
        time.sleep(0.05)  # (the other threads come meanwhile)
        return read(path, *args, **kw)

    monkeypatch.setattr(cppzarr, "read_zarr", spy)
    monkeypatch.setattr(Z, "_decode_mended", lambda: False)
    monkeypatch.setattr(Z, "_first_done", False)
    if first == "write":
        write_zarr(ref[:4], folder / "good.zarr", bbox=(0, 0, 0, 4, *ref.shape[1:]), create=False)
        assert calls == [("first.zarr", 1)]
    results = []
    readers = [
        threading.Thread(
            target=lambda: results.append(
                petakit5d.io.read_zarr(folder / "good.zarr", num_threads=2)
            )
        )
        for _ in range(3)
    ]
    for t in readers:
        t.start()
    for t in readers:
        t.join()
    assert calls == [("first.zarr", 1), *[("good.zarr", TWO)] * 3]
    assert len(results) == 3 and all(np.array_equal(r, ref) for r in results)
    # a cpp-zarr with the fix: nothing to do
    calls.clear()
    monkeypatch.setattr(Z, "_decode_mended", lambda: True)
    monkeypatch.setattr(Z, "_first_done", False)
    petakit5d.io.read_zarr(folder / "good.zarr", num_threads=2)
    assert calls == [("good.zarr", TWO)] and Z._first_done


def test_without_a_temporary_folder_the_first_decode_has_one_thread(data, monkeypatch):
    # (no room for the small array: the call itself is then the first decode)
    import cppzarr

    folder, ref = data
    calls, read = [], cppzarr.read_zarr

    def spy(path, *args, **kw):
        calls.append((Path(path).name, kw.get("num_threads")))
        return read(path, *args, **kw)

    def full(*a, **k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cppzarr, "read_zarr", spy)
    monkeypatch.setattr(Z, "_decode_mended", lambda: False)
    monkeypatch.setattr(Z, "_first_done", False)
    with monkeypatch.context() as m:
        m.setattr(Z.tempfile, "TemporaryDirectory", full)
        got = petakit5d.io.read_zarr(folder / "good.zarr", num_threads=2)
        assert np.array_equal(got, ref) and calls == [("good.zarr", 1)] and not Z._first_done
    petakit5d.io.read_zarr(folder / "good.zarr", num_threads=2)
    assert calls[1:] == [("first.zarr", 1), ("good.zarr", TWO)] and Z._first_done


def test_a_read_inside_the_first_decode_does_not_block(data, monkeypatch):
    # (a signal handler or a finalizer of the same thread that reads a zarr)
    import cppzarr

    folder, ref = data
    write, inner = cppzarr.write_zarr, []

    def spy(path, *args, **kw):
        if Path(path).name == "first.zarr" and not inner:
            inner.append(None)
            inner[0] = petakit5d.io.read_zarr(folder / "good.zarr", num_threads=2)
        return write(path, *args, **kw)

    monkeypatch.setattr(cppzarr, "write_zarr", spy)
    monkeypatch.setattr(Z, "_decode_mended", lambda: False)
    monkeypatch.setattr(Z, "_first_done", False)
    out = []
    t = threading.Thread(
        target=lambda: out.append(petakit5d.io.read_zarr(folder / "good.zarr", num_threads=2)),
        daemon=True,
    )
    t.start()
    t.join(30)
    assert not t.is_alive(), "blocked on its own lock"
    assert np.array_equal(out[0], ref) and np.array_equal(inner[0], ref)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_a_decode_error_that_another_chunks_error_hides(tmp_path):
    # (one thread's chunk is damaged; the other's is a pipe, which can't be read, and is opened by
    # this test only later: the read tells the last error, the pipe's)
    code = """if True:
        import json, os, sys, threading, time
        import numpy as np
        from petakit5d.io import read_zarr, write_zarr
        d, seen, wrong = sys.argv[1], set(), 0
        ref = (np.random.default_rng(0).poisson(5, (16, 64, 64)) + np.arange(64)).astype("u2")
        for name in ("good", "bad"):
            write_zarr(ref, f"{d}/{name}", block_size=(8, 64, 64))
        with open(f"{d}/bad/0.0.0", "r+b") as fh:
            raw = bytearray(fh.read())
            raw[2] ^= 0x04
            fh.seek(0)
            fh.write(raw)
        os.unlink(f"{d}/bad/1.0.0")
        os.mkfifo(f"{d}/bad/1.0.0")
        def read():
            try:
                read_zarr(f"{d}/bad", num_threads=2)
            except RuntimeError as err:
                seen.add("Decompression" in str(err))
        for _ in range(5):
            t = threading.Thread(target=read)
            t.start()
            while t.is_alive():
                try:
                    fd = os.open(f"{d}/bad/1.0.0", os.O_WRONLY | os.O_NONBLOCK)
                except OSError:  # (not opened by the read yet, or never)
                    time.sleep(0.01)
                    continue
                time.sleep(0.2)
                os.close(fd)
                t.join()
            for _ in range(3):
                wrong += int((read_zarr(f"{d}/good", num_threads=2) != ref).sum())
        print(json.dumps([sorted(seen), wrong]))"""
    seen, wrong = child(code, tmp_path)
    assert seen and wrong == 0


@pytest.mark.parametrize(
    ("names", "mended"),
    [
        (["cpp_zarr-1.9.0.dist-info", "numpy-2.4.0.dist-info"], False),
        (["cpp_zarr-1.10.0.dist-info"], True),
        (["cpp_zarr-1.10.0rc1.dist-info"], True),
        (["cpp_zarr-1.10.0.dev0.dist-info"], True),
        (["cpp_zarr-2.0.dist-info"], True),
        (["cpp_zarr-1.9.0.dist-info", "cpp_zarr-1.10.0.dist-info"], False),
        (["numpy-2.4.0.dist-info"], False),
    ],
)
def test_which_versions_are_guarded(monkeypatch, tmp_path, names, mended):
    import cppzarr

    for n in [*names, "cppzarr"]:
        (tmp_path / n).mkdir()
    monkeypatch.setattr(cppzarr, "__file__", str(tmp_path / "cppzarr" / "__init__.py"))
    assert Z._decode_mended.__wrapped__() is mended


def test_the_version_is_the_installed_ones():
    from importlib import metadata

    v = metadata.version("cpp-zarr").split(".")
    assert Z._decode_mended() is ((int(v[0]), int(v[1])) >= Z._DECODE_MENDED)


def test_an_error_imports_nothing(data):
    # (a module that is being imported at a fork can never be imported in the child)
    code = """if True:
        import json, sys
        from petakit5d.io import read_zarr, zarr
        d = sys.argv[1]
        read_zarr(d + "/good.zarr", num_threads=1)
        before = set(sys.modules)
        try:
            read_zarr(d + "/bad.zarr", num_threads=1)
        except RuntimeError:
            pass
        read_zarr(d + "/good.zarr", num_threads=1)
        zarr.decode_error_seen()
        print(json.dumps(sorted(set(sys.modules) - before)))"""
    assert child(code, data[0]) == []


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("fmt", [2, 3])
def test_writes_into_parts_of_chunks_use_other_decoders(tmp_path, fmt, threads):
    # (why writes need no guard: cpp-zarr's own calls, in a process whose decoders are damaged)
    code = """if True:
        import glob, json, os, sys
        import cppzarr, numpy as np
        d, fmt, nt = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
        ref = (np.random.default_rng(0).poisson(5, (32, 128, 128)) + np.arange(128)).astype("u2")
        kw = {"zarr_format": 3, "shards": [32, 128, 128]} if fmt == 3 else {}
        for name in ("good", "bad", "part"):
            cppzarr.write_zarr(f"{d}/{name}", ref, chunks=[16, 64, 64], order="C", **kw)
        for f in glob.glob(f"{d}/bad/**/*", recursive=True):
            if os.path.isfile(f) and not f.endswith("zarr.json"):
                raw = bytearray(open(f, "rb").read())
                raw[2] ^= 0x04
                open(f, "wb").write(raw)
        def wrong(name, want):
            return int((cppzarr.read_zarr(f"{d}/{name}", order="C", num_threads=nt) != want).sum())
        box, res = ([1, 3, 5], [31, 121, 122]), {"before": wrong("good", ref)}
        new = np.full([b - a for a, b in zip(*box)], 7, "u2")
        try:
            cppzarr.write_zarr(f"{d}/bad", new, *box, order="C", num_threads=nt)
        except RuntimeError:
            res["after a write's own error"] = max(wrong("good", ref) for _ in range(20))
        # (with several threads a read may by chance get only decoders that are right)
        for _ in range(100):
            try:
                wrong("bad", ref)
            except RuntimeError:
                res["after a read's error"] = wrong("good", ref)
                if res["after a read's error"]:
                    break
        cppzarr.write_zarr(f"{d}/part", new, *box, order="C", num_threads=nt)
        cppzarr.release_buffers()
        ref[tuple(slice(a, b) for a, b in zip(*box))] = 7
        print(json.dumps(res | {"written": wrong("part", ref)}))"""
    r = child(code, tmp_path, fmt, threads)
    assert r["before"] == r["after a write's own error"] == r["written"] == 0
    assert (r["after a read's error"] > 0) == AFFECTED, "does cpp-zarr still have the fault?"


def job(folder, jobs, bs, how):
    """a job of batch 1 of (function, array, output) tasks, run as before or by a task runner"""
    recs = [task_record(Task(f"ztasks:{f}", [f"{folder}/{a}.zarr", f"{folder}/{o}"],
                             path=[str(folder)]), "python") for f, a, o in jobs]  # fmt: skip
    ins = [f"{folder}/{a}.zarr" for _, a, _ in jobs]
    outs = [f"{folder}/{o}" for *_, o in jobs]
    call = Call(ins, outs, recs, {"task_batch_num": bs, "language": "python"})
    keys = batch_keys(-(-len(jobs) // bs), 1, False)
    extra = {"runner": RUNNER, "task_runner": {"version": 1, "keys": keys, "skip": []}}
    d = write_call(call, folder / "call", None if how == "as before" else extra)
    if how == "resubmitted":
        Claims(d).mark_resubmitted(1)
    return d


def run_job(d, **more):
    env = dict(os.environ, PYTHONPATH=SRC_ROOT, **more)
    for name in ("SLURM_JOB_ID", "SLURM_CPUS_PER_TASK", "PETAKIT5D_RUNNER_STATE"):
        env.pop(name, None)
    cmd = [sys.executable, "-u", "-m", "petakit5d.jobs.exec", d, "1"]
    return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)


needs_exec = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Slurm jobs: Linux")


def test_every_cpu_read_goes_through_the_guard():
    # (a new cppzarr.read_zarr in the package would leave the damage unseen; the GPU's reads don't
    # use the decoders that are kept, and petakit5d.testing isn't part of a pipeline)
    root = Path(petakit5d.__file__).parent
    found = {}
    for p in sorted(root.rglob("*.py")):
        name = p.relative_to(root).as_posix()
        n = len(re.findall(r"cppzarr\.read_zarr(?:_batch)?\b(?!`)", p.read_text("utf-8")))
        if n and not name.startswith("testing/"):
            found[name] = n
    # (io/zarr.py: a read, a read again, and the first decode of a process, all through _call)
    assert found == {"io/zarr.py": 3, "gpu/zarr.py": 1, "gpu/selftest.py": 1}
    text = (root / "io" / "zarr.py").read_text("utf-8")
    assert len(re.findall(r"\b_call(?:_alone)?\(cppzarr\.read_zarr,", text)) == 3


@needs_exec
@pytest.mark.parametrize("how", ["as before", "runner", "resubmitted"])
def test_a_jobs_next_task_after_a_caught_error_runs_in_a_new_process(data, how):
    folder, ref = data
    tasks = [("copy", "good", "a.npy"), ("catch", "bad", "b.npy"), ("copy", "good", "c.npy"),
             ("copy", "good", "d.npy")]  # fmt: skip
    r = run_job(job(folder, tasks, 4, how))
    assert r.returncode == 0, r.stdout + r.stderr
    for o in "acd":
        np.testing.assert_array_equal(np.load(folder / f"{o}.npy"), ref)
    ids = [(folder / f"{o}.npy.pid").read_text().split() for o in "acd"]
    assert ids[1] == ids[2] and ids[0][0] == ids[1][0], "one new process, in the job's place"
    assert (ids[0][1] != ids[1][1]) == AFFECTED
    assert r.stdout.count("a new process runs") == AFFECTED


@needs_exec
@pytest.mark.parametrize("how", ["as before", "runner"])
def test_no_task_sees_where_its_process_goes_on(data, how):
    # (else the jobs it submits would leave out their first tasks)
    folder, _ = data
    (folder / "ztasks.py").write_text(
        "import os\n\ndef env(src, out):\n    with open(out, 'w') as fh:\n"
        "        fh.write(os.environ.get('PETAKIT5D_FIRST_TASK', 'none'))\n"
    )
    d = job(folder, [("env", "good", "a"), ("env", "good", "b")], 2, how)
    r = run_job(d, PETAKIT5D_FIRST_TASK="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (folder / "b").read_text() == "none"
    # (a process with claims finds the finished tasks by their outputs)
    assert (folder / "a").exists() == (how == "runner")


@needs_exec
def test_a_jobs_next_task_after_a_failed_one_runs_in_a_new_process(data):
    folder, ref = data
    r = run_job(job(folder, [("copy", "bad", "b.npy"), ("copy", "good", "c.npy")], 2, "runner"))
    assert r.returncode == 1
    np.testing.assert_array_equal(np.load(folder / "c.npy"), ref)


@pytest.mark.parametrize("how", ["as before", "runner", "resubmitted"])
def test_without_a_new_process_the_job_ends(data, monkeypatch, how, capsys):
    if how != "as before" and not sys.platform.startswith("linux"):
        pytest.skip("Task runners run on Linux only.")
    folder, _ = data
    for name in ("SLURM_JOB_ID", "SLURM_CPUS_PER_TASK"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "ztasks", raising=False)
    monkeypatch.setattr(Z, "_decode_mended", lambda: False)

    def no_exec(*a):
        raise OSError("no exec")

    monkeypatch.setattr(runner, "_reexec", no_exec)
    monkeypatch.setattr(job_exec, "limit_library_threads", lambda: None)
    d = job(folder, [("note", "good", "a.npy"), ("copy", "good", "c.npy")], 2, how)
    # (the first task notes an error, without damage to this process)
    (folder / "ztasks.py").write_text(
        TASKS + "\ndef note(src, out):\n    from petakit5d.io import zarr\n"
        "    zarr._errors.append(RuntimeError('Decompression error'))\n"
        "    open(out, 'w').close()\n"
    )
    assert job_exec.run_batch(d, 1) == 1
    assert "no exec" in capsys.readouterr().out
    assert (folder / "a.npy").exists() and not (folder / "c.npy").exists()
    if how == "runner":
        assert "t2" not in Claims(d).names(), "the task is given back"


def test_a_pool_worker_ends_after_the_error_and_is_replaced(data, capsys):
    # (more damaged arrays than the pool replaces crashed workers)
    folder, ref = data
    outs, tasks = [], []
    for k in range(3):
        for f, a in (("copy", "bad"), ("copy", "good")):
            outs.append(f"{folder}/{a}_{k}.npy")
            tasks.append(Task(f"ztasks:{f}", [f"{folder}/{a}.zarr", outs[-1]], path=[str(folder)]))
    done = run_on_pool([f"{folder}/good.zarr"] * 6, outs, tasks, worker_num=1)
    out = capsys.readouterr().out
    assert done == [False, True] * 3, out
    for k in range(3):
        np.testing.assert_array_equal(np.load(folder / f"good_{k}.npy"), ref)
    assert out.count("ended itself after a zarr decode error; started a new one") == 3 * AFFECTED


def test_the_isolation_harness_stops(data, monkeypatch, capsys):
    folder, _ = data
    monkeypatch.setattr(Z, "_decode_failed", True)
    monkeypatch.setattr("petakit5d.jobs.isolation._job_like_start", lambda: None)
    recs = [task_record(Task("ztasks:copy", [f"{folder}/good.zarr", f"{folder}/{o}.npy"],
                             path=[str(folder)]), "python") for o in "ab"]  # fmt: skip
    spec = folder / "spec.json"
    spec.write_text(json.dumps({"tasks": recs}))
    monkeypatch.setattr(sys, "path", list(sys.path))
    assert isolation_main(["sequence", str(spec), "0,1", str(folder / "rec")]) == 1
    assert (folder / "a.npy").exists() and not (folder / "b.npy").exists()


# --- calls of several threads ------------------------------------------------------------------


class Reads:
    """a stand-in for cppzarr's reads: "slow..." waits for ``leave``, "bad" fails,
    "inner..." calls ``inner`` from inside the call; ``log`` tells what ran, in order"""

    def __init__(self, monkeypatch):
        import cppzarr

        self.log, self.inside, self.leave = [], threading.Event(), threading.Event()
        self.inner = None
        monkeypatch.setattr(cppzarr, "read_zarr", self.read)
        monkeypatch.setattr(cppzarr, "release_buffers", lambda: self.log.append("mended"))
        monkeypatch.setattr(Z, "_decode_mended", lambda: False)

    def read(self, path, *args, **kw):
        path = str(path)
        self.log.append(path)
        if path.startswith("slow"):
            self.inside.set()
            assert self.leave.wait(30)
        if path == "bad":
            raise RuntimeError(DECODE)
        if path.startswith("inner"):
            self.inner()
        return f"{path} {self.log.count(path)}"


@pytest.fixture
def reads(monkeypatch):
    r = Reads(monkeypatch)
    yield r
    r.leave.set()
    assert not Z._running and Z._alone is None and not Z._errors


class Thread(threading.Thread):
    def __init__(self, func, *args, **kw):
        super().__init__(daemon=True)
        self.call, self.result = (func, args, kw), None
        self.start()

    def run(self):
        func, args, kw = self.call
        try:
            self.result = func(*args, **kw)
        except BaseException as e:  # noqa: BLE001 (looked at by the test)
            self.result = e

    def end(self):
        self.join(30)
        assert not self.is_alive(), "blocked"
        return self.result


def fail():
    with pytest.raises(RuntimeError, match="Error code: 0"):
        Z._czarr_read("bad")


def test_a_read_beside_the_error_is_done_again_and_no_other_starts_before(reads):
    slow = Thread(Z._czarr_read, "slow")
    assert reads.inside.wait(30)
    fail()
    later = [Thread(Z._czarr_read, f"later {k}") for k in range(3)]
    time.sleep(0.2)
    assert reads.log == ["slow", "bad"], "not mended, and none started, while one runs"
    reads.leave.set()
    assert slow.end() == "slow 2", "the second read's result"
    assert sorted(t.end() for t in later) == [f"later {k} 1" for k in range(3)]
    assert reads.log[2] == "mended" and reads.log.count("mended") == 1
    # and then as before the error: a read doesn't wait for another
    reads.leave.clear()
    reads.inside.clear()
    slow = Thread(Z._czarr_read, "slow")
    assert reads.inside.wait(30)
    assert Z._czarr_read("beside") == "beside 1"
    reads.leave.set()
    assert slow.end() == "slow 3"


def test_two_reads_beside_the_error_are_done_again_one_by_one(reads):
    slow = [Thread(Z._czarr_read, f"slow {k}") for k in range(2)]
    until = time.monotonic() + 30
    while len(reads.log) < 2 and time.monotonic() < until:
        time.sleep(0.01)
    fail()
    reads.leave.set()
    assert [t.end() for t in slow] == ["slow 0 2", "slow 1 2"]


def test_nothing_starts_while_a_read_is_done_again(reads, monkeypatch):
    import cppzarr

    second, end = threading.Event(), threading.Event()

    def read(path):
        r = reads.read(path)
        if r == "slow 2":
            second.set()
            assert end.wait(30)
        return r

    monkeypatch.setattr(cppzarr, "read_zarr", read)
    slow = Thread(Z._czarr_read, "slow")
    assert reads.inside.wait(30)
    fail()
    reads.leave.set()
    assert second.wait(30)
    later = Thread(Z._czarr_read, "later")
    time.sleep(0.3)
    try:
        assert "later" not in reads.log
    finally:
        end.set()
    assert slow.end() == "slow 2" and later.end() == "later 1"


def test_a_failed_read_beside_the_error_is_done_again(reads, monkeypatch):
    import cppzarr

    tries = []

    def once(path, **kw):
        tries.append(path)
        if path == "bad" or tries.count(path) == 1:
            if path != "bad":
                reads.inside.set()
                assert reads.leave.wait(30)
            raise RuntimeError(f"Decompression error of {path}")
        return "right"

    monkeypatch.setattr(cppzarr, "read_zarr", once)
    t = Thread(Z._czarr_read, "beside")
    assert reads.inside.wait(30)
    with pytest.raises(RuntimeError, match="error of bad"):
        Z._czarr_read("bad")
    reads.leave.set()
    assert t.end() == "right" and tries == ["beside", "bad", "beside"]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
@pytest.mark.parametrize("beside", [True, False])
def test_a_child_forked_beside_a_read_mends_first(reads, beside):
    # (the read's thread may have given a damaged decoder back before the fork; its error comes to
    # the parent only)
    import signal

    slow = Thread(Z._czarr_read, "slow")
    assert reads.inside.wait(30)
    if not beside:
        reads.leave.set()
        slow.end()
    reads.log.clear()
    r, w = os.pipe()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # (Python's, of a fork beside threads)
        pid = os.fork()
    if pid == 0:
        try:
            # (a child that hangs ends by itself, so that the test fails and doesn't hang too)
            signal.signal(signal.SIGALRM, signal.SIG_DFL)
            signal.alarm(20)
            Z._czarr_read("good")
            Z._czarr_read("again")
            os.write(w, json.dumps(reads.log).encode())
        finally:
            os._exit(0)
    os.close(w)
    try:
        with os.fdopen(r) as fh:
            log = fh.read()
    finally:
        os.waitpid(pid, 0)
        reads.leave.set()
        slow.end()
    assert log, "the child hung or failed"
    assert json.loads(log) == ["mended"] * beside + ["good", "again"]


def test_a_read_that_ended_while_the_failing_call_ran_is_warned_of(reads, monkeypatch):
    import cppzarr

    def read(path):
        if path == "bad":
            assert Thread(Z._czarr_read, "short").end() == "short"
            raise RuntimeError(DECODE)
        return path

    monkeypatch.setattr(cppzarr, "read_zarr", read)
    with pytest.warns(Z.ZarrDecodeStateWarning, match="Error code: 0") as w:
        fail()
    assert len(w) == 1 and w[0].message.identifier == "petakit5d:io:zarrDecodeState"
    # (where warnings are errors the caller still gets cpp-zarr's)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fail()


def test_ctrl_c_in_a_waiting_thread(reads):
    import _thread

    slow = Thread(Z._czarr_read, "slow")
    assert reads.inside.wait(30)
    fail()
    timer = threading.Timer(0.3, _thread.interrupt_main)
    with pytest.raises(KeyboardInterrupt):
        timer.start()  # (inside: on a slow machine it can end before the read starts)
        Z._czarr_read("later")
    timer.join()
    assert "later" not in reads.log and len(Z._running) == 1
    reads.leave.set()
    assert slow.end() == "slow 2" and Z._czarr_read("later") == "later 1"


def test_a_read_inside_a_read_never_waits(reads):
    seen = []

    def inner():
        # (as a signal handler does: this thread is inside a read)
        if seen:
            return
        seen.append(Z._czarr_read("nested"))
        Thread(fail).end()
        try:
            Z._czarr_read("nested")
        except Z.ZarrDecodeStateError as e:
            assert e.identifier == "petakit5d:io:zarrDecodeState"
            seen.append(str(e))

    reads.inner = inner
    t = Thread(Z._czarr_read, "inner")
    assert t.end() == "inner 2"
    assert seen[0] == "nested 1" and len(seen) == 2 and "inside a read" in seen[1]
    # a read whose nested read's thread failed is itself done again
    seen.clear()
    reads.log.clear()
    reads.inner = lambda: Thread(fail).end() if reads.log.count("inner read") == 1 else None
    assert Thread(Z._czarr_read, "inner read").end() == "inner read 2"


def test_a_signal_handler_that_reads_while_its_thread_waits(reads):
    signal = pytest.importorskip("signal")
    if not hasattr(signal, "setitimer"):
        pytest.skip("needs setitimer")
    got = []

    def handler(*_):
        threading.Timer(0.2, reads.leave.set).start()
        got.append(Z._czarr_read("handler"))

    slow = Thread(Z._czarr_read, "slow")
    assert reads.inside.wait(30)
    fail()
    old = signal.signal(signal.SIGALRM, handler)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.2)
        assert Z._czarr_read("later") == "later 1"
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    assert got == ["handler 1"] and slow.end() == "slow 2"


def test_the_error_keeps_no_arrays(reads):
    import gc
    import weakref

    class Out:
        pass

    out = Out()
    ref = weakref.ref(out)
    gc.disable()
    try:
        try:
            Z._czarr_read("bad", out=out)
        except RuntimeError:
            pass
        del out
        assert ref() is None
    finally:
        gc.enable()


THREADS = """if True:
    import json, os, sys, threading, warnings
    import cppzarr
    import numpy as np
    from petakit5d.decon.file import read_frame
    from petakit5d.io import read_zarr, write_zarr, zarr
    d, nt, how = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    ref = (np.random.default_rng(0).poisson(5, (16, 256, 256)) + np.arange(256)).astype("u2")
    for name in ("good", "bad"):
        write_zarr(ref, f"{d}/l_{name}.zarr", block_size=(16, 128, 128))
    for f in os.listdir(f"{d}/l_bad.zarr"):  # (every chunk, so that every thread meets one)
        if not f.startswith("."):
            with open(f"{d}/l_bad.zarr/{f}", "r+b") as fh:
                raw = bytearray(fh.read())
                raw[2] ^= 0x04
                fh.seek(0)
                fh.write(raw)
    def wrong(a):
        return int((a != ref).sum())
    warnings.simplefilter("ignore")
    if how == "read-ahead":
        # the good read decodes after the damage and ends after the error
        real, inside, failed, tries = cppzarr.read_zarr, threading.Event(), threading.Event(), []
        def read(path, *a, **k):
            if "l_good" in path and not tries:
                inside.set()
                failed.wait(30)
                r = real(path, *a, **k)
                tries.append(wrong(k["out"].reshape(ref.shape)))
                return r
            return real(path, *a, **k)
        cppzarr.read_zarr = read
        def ahead():
            inside.wait(30)
            read_frame(f"{d}/l_bad.zarr")  # (prints the error and goes on)
            failed.set()
        t = threading.Thread(target=ahead)
        t.start()
        a = read_zarr(f"{d}/l_good.zarr", num_threads=nt)
        t.join()
        res = {"first try": tries[0], "wrong": wrong(a)}
    else:
        warnings.simplefilter("always")
        warned, bad, n = [], [], [0, 0]
        warnings.showwarning = lambda m, *a: warned.append(getattr(m, "identifier", str(m)))
        def many(k):
            for i in range(25):
                if (i + k) % 5 == 0:
                    try:
                        read_zarr(f"{d}/l_bad.zarr", num_threads=nt)
                    except RuntimeError:
                        n[1] += 1
                else:
                    bad.append(wrong(read_zarr(f"{d}/l_good.zarr", num_threads=nt)))
        ts = [threading.Thread(target=many, args=(k,), daemon=True) for k in range(6)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(60)
        res = {"alive": sum(t.is_alive() for t in ts), "read": len(bad), "failed": n[1],
               "wrong": sum(w > 0 for w in bad), "warned": len(warned)}
    print(json.dumps(res | {"after": wrong(read_zarr(f"{d}/l_good.zarr", num_threads=nt))}))"""


@pytest.mark.parametrize("threads", [1, 4])
def test_a_read_beside_a_failing_read_ahead_is_right(tmp_path, threads):
    r = child(THREADS, tmp_path, threads, "read-ahead")
    assert (r["first try"] > 0) == AFFECTED, "does cpp-zarr still have the fault?"
    assert r["wrong"] == 0 and r["after"] == 0


@pytest.mark.parametrize("threads", [1, 2])
def test_many_threads_read_right_beside_failing_reads(tmp_path, threads):
    r = child(THREADS, tmp_path, threads, "many")
    assert r["alive"] == 0 and r["read"] == 120 and r["failed"] == 30
    assert r["after"] == 0
    # (a read that began and ended inside a failing one can't be called back: only warned of)
    assert r["wrong"] == 0 or r["warned"] > 0


def test_the_callers_loop_reads_right_after_a_failed_task(data, monkeypatch):
    folder, ref = data
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "ztasks", raising=False)
    recs = [task_record(Task("ztasks:copy", [f"{folder}/{a}.zarr", f"{folder}/{a}.npy"],
                             path=[str(folder)]), "python") for a in ("bad", "good")]  # fmt: skip
    with pytest.raises(RuntimeError):
        run_record(recs[0])
    run_record(recs[1])
    np.testing.assert_array_equal(np.load(folder / "good.npy"), ref)
