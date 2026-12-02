"""The local pool's CPU shares (jobs.local, core.threads).

- The workers get their blocks of the CPUs the process had when the package was imported
  (``core.threads.affinity_cpus``), also when the calling thread has since been bound to one CPU,
  as libgomp binds the main thread with ``OMP_PROC_BIND`` at its first parallel region: the
  workers would otherwise inherit that one CPU.
- Where the pool can't bind its workers (no affinity: macOS, Windows), each worker's
  ``available_cpus()`` is still its share (``core.threads.limit_cpus``).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from petakit5d.core import threads
from petakit5d.jobs import local
from petakit5d.jobs.tasks import Task

TASKS = """
import json
import os
import time

from petakit5d.jobs import local


def info(output_fn):
    from petakit5d.core.threads import available_cpus

    w = local.worker_info()
    rec = {
        "worker": None if w is None else w.id,
        "threads": None if w is None else w.threads,
        "available": available_cpus(),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
    }
    # (long enough for every worker to take a task)
    time.sleep(0.5)
    tmp = f"{output_fn}_{os.getpid()}"
    with open(tmp, "w") as fh:
        fh.write(json.dumps(rec))
    os.replace(tmp, output_fn)
"""


@pytest.fixture
def tasks_root(tmp_path, monkeypatch):
    root = tmp_path / "userlib"
    root.mkdir()
    (root / "bindtasks.py").write_text(TASKS)
    monkeypatch.setattr(sys, "path", list(sys.path))
    yield str(root)
    sys.modules.pop("bindtasks", None)


def _run(tmp_path, root, n, workers):
    ins, outs = [], []
    for k in range(n):
        i = tmp_path / f"in_{k}.txt"
        i.write_text("x")
        ins.append(str(i))
        outs.append(str(tmp_path / f"out_{k}.json"))
    t = [Task("bindtasks:info", [o], path=[root]) for o in outs]
    assert local.run_on_pool(ins, outs, t, worker_num=workers) == [True] * n
    return [json.loads(Path(o).read_text()) for o in outs]


def _cpus():
    cpus = threads.affinity_cpus()
    return [] if cpus is None else list(cpus)


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="no CPU affinity here")
def test_workers_get_their_blocks_when_this_thread_is_bound_to_one_cpu(tmp_path, tasks_root):
    cpus = _cpus()
    if len(cpus) < 2 or threads.available_cpus() < 2:
        pytest.skip("needs 2 or more CPUs")
    share = threads.available_cpus() // 2
    before = os.sched_getaffinity(0)
    # (as libgomp binds the main thread with OMP_PROC_BIND)
    os.sched_setaffinity(0, {cpus[0]})
    try:
        recs = _run(tmp_path, tasks_root, 4, 2)
    finally:
        os.sched_setaffinity(0, before)
    blocks = {r["worker"]: tuple(r["affinity"]) for r in recs}
    assert set(blocks) == {1, 2}
    assert blocks[1] == tuple(cpus[:share]) and blocks[2] == tuple(cpus[share : 2 * share])
    assert {r["available"] for r in recs} == {share}


def test_workers_use_their_share_without_binding(tmp_path, tasks_root, monkeypatch):
    # (macOS and Windows have no affinity to bind the workers to)
    if threads.available_cpus() < 2:
        pytest.skip("needs 2 or more CPUs")
    monkeypatch.setattr(threads, "affinity_cpus", lambda: None)
    share = threads.available_cpus() // 2
    recs = _run(tmp_path, tasks_root, 4, 2)
    assert {r["threads"] for r in recs} == {share}
    assert {r["available"] for r in recs} == {share}
    if hasattr(os, "sched_getaffinity"):
        # (unbound: each worker has the process's CPUs, but uses its share)
        assert all(len(r["affinity"]) >= threads.available_cpus() for r in recs)


def test_limit_cpus_caps_this_process(monkeypatch):
    monkeypatch.setattr(threads, "_AVAILABLE", 8)
    assert threads.limit_cpus(3) == 3 and threads.available_cpus() == 3
    assert threads.resolve_threads(None) == 3 and threads.resolve_threads(5) == 3
    assert threads.limit_cpus(0) == 1
    # (never above what the process may use)
    monkeypatch.setattr(threads, "_AVAILABLE", 2)
    assert threads.limit_cpus(16) == 2


def test_the_import_time_cpus_are_kept(monkeypatch):
    if not hasattr(os, "sched_getaffinity"):
        assert threads.affinity_cpus() is None
        return
    cpus = threads.affinity_cpus()
    assert cpus is not None and len(cpus) == threads._affinity_count()
    assert local._affinity() == list(cpus)
