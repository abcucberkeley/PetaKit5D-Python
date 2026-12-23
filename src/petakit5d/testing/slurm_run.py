"""Jobs that run: ``JobRunner`` starts the commands that the fake Slurm (``testing.slurm_fake``)
got, as Slurm would: a call in cluster mode, its jobs and the jobs that they submit are the real
ones. For tests of what waits for what: a call whose jobs wait for each other doesn't end here
either."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

__all__ = ["JobRunner"]


class JobRunner(threading.Thread):
    """runs the jobs that ``fake`` took, in the order of their submission, ``at_once`` of them at
    once; a job starts at the earliest ``delay`` seconds after its submission, and one that is
    cancelled before doesn't run. ``result(array_id, nth)``: the result(s) of the nth job (from 0)
    with this array index that this process (not a job) submitted; ``most`` is then the largest
    number of such jobs in the queue whose result isn't there yet. ``largest``: the most jobs in the
    queue at once, whoever submitted them."""

    def __init__(
        self,
        fake: Any,
        folder: Path,
        *,
        at_once: float = 8,
        delay: float = 0,
        result: Callable[[int, int], str | list[str]] | None = None,
    ) -> None:
        super().__init__(daemon=True)
        import petakit5d

        self.fake, self.folder = fake, folder
        self.at_once, self.delay, self.result = at_once, delay, result
        root = Path(petakit5d.__file__).resolve().parents[1]
        self.launch = f"PYTHONPATH={root} {sys.executable}"  # (for PythonLaunchStr)
        self.lines: list[str] = []
        self.times: list[float] = []
        self.pending: list[int] = []
        self.running: dict[int, subprocess.Popen] = {}
        self.ended: list[int] = []
        self.results: dict[int, list[str]] = {}  # of this process's jobs
        self.most = 0
        self.largest = 0
        self.over = threading.Event()
        # as Slurm: a job is in the queue when sbatch returns, and jobs that submit at the same
        # moment get different ids, in the order of the log
        stub = fake.folder / "sbatch"
        text = stub.read_text()
        first, last = 'D="$(dirname "$0")"\n', 'echo "Submitted batch job $n"'
        assert text.count(first) == 1 and text.count(last) == 1
        lock = (
            'while ! mkdir "$D/lock" 2>/dev/null; do sleep 0.01; done\n'
            """trap 'rmdir "$D/lock"' EXIT\n"""
        )
        text = text.replace(first, first + lock)
        text = text.replace(
            last,
            'for a in "$@"; do case "$a" in --comment=*) printf %s "${a#--comment=}" > '
            f'"$D/jobs/${{n}}_${{arr}}.comment" ;; esac; done\n'
            # (not over the state of a job that was started meanwhile: noclobber)
            f'(set -C; echo PD > "$D/state/${{n}}_${{arr}}") 2>/dev/null\n{last}',
        )
        stub.write_text(text)
        # (squeue -o %k: the job's comment, by which a call knows its jobs)
        stub = fake.folder / "squeue"
        text, last = stub.read_text(), '-e "s/%r/$reason/g"'
        assert text.count(last) == 1
        comment = ' -e "s/%k/$(cat "$D/jobs/$id.comment" 2>/dev/null)/g"'
        stub.write_text(text.replace(last, last + comment))

    def array_id(self, k: int) -> int:
        m = re.search(r"--array=([0-9]+)", self.lines[k])
        assert m is not None, self.lines[k]
        return int(m.group(1))

    def own(self, k: int) -> bool:
        """whether this process submitted a job, as a single job (their folders have its id)"""
        return re.search(rf"_single_\w*_{os.getpid()}_", self.lines[k]) is not None

    def _state(self, k: int, state: str) -> None:
        # (by a rename: squeue reads it meanwhile)
        fn = self.fake.folder / "state" / f"{1000 + k}_{self.array_id(k)}"
        tmp = fn.with_name(fn.name + ".tmp")
        tmp.write_text(state + "\n")
        os.replace(tmp, fn)

    def _step(self) -> None:
        sent = [x for x in self.fake.calls("sbatch") if "--test-only" not in x]
        for line in sent[len(self.lines) :]:
            k = len(self.lines)
            self.lines.append(line)
            self.times.append(time.monotonic())
            self.pending.append(k)
            self._state(k, "PD")
            if self.own(k) and self.result is not None:
                a = self.array_id(k)
                nth = sum(self.array_id(j) == a for j in self.results)
                paths = self.result(a, nth)
                self.results[k] = [paths] if isinstance(paths, str) else list(paths)
        for k, p in list(self.running.items()):
            if p.poll() is not None:
                del self.running[k]
                self.ended.append(k)
                self._state(k, "done")
        cancelled = " ".join(self.fake.calls("scancel"))
        for k in list(self.pending):
            if f"{1000 + k}_{self.array_id(k)}" in cancelled:
                self.pending.remove(k)
                self._state(k, "done")
        queue = [k for k in (*self.pending, *self.running) if k in self.results]
        left = sum(not all(os.path.exists(p) for p in self.results[k]) for k in queue)
        self.most = max(self.most, left)
        self.largest = max(self.largest, len(self.pending) + len(self.running))
        for k in list(self.pending):
            ready = time.monotonic() - self.times[k] >= self.delay
            if ready and len(self.running) < self.at_once:
                self.pending.remove(k)
                self._start_job(k)

    def _start_job(self, k: int) -> None:
        self._state(k, "R")
        job, task = str(1000 + k), str(self.array_id(k))
        m = re.search(r"--cpus-per-task=(\d+)", self.lines[k])
        cpus = m.group(1) if m else "1"
        env = {
            **os.environ,
            "SLURM_JOB_ID": job,
            "SLURM_ARRAY_JOB_ID": job,
            "SLURM_ARRAY_TASK_ID": task,
            "SLURM_CPUS_PER_TASK": cpus,
            "SLURM_MEM_PER_NODE": str(int(cpus) * 21418),
            "SLURMD_NODENAME": "node12",
        }
        with open(self.folder / f"job_{job}.txt", "w") as fh:
            self.running[k] = subprocess.Popen(
                ["bash", "-c", self.lines[k].split("--wrap=", 1)[1]],
                env=env,
                stdout=fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    def run(self) -> None:
        while not self.over.is_set():
            self._step()
            time.sleep(0.05)

    def end(self) -> None:
        """stops looking for jobs and ends those that still run"""
        self.over.set()
        self.join(30)
        for p in self.running.values():
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()

    def output(self) -> str:
        """what the jobs printed"""
        return "".join(p.read_text() for p in sorted(self.folder.glob("job_*.txt")))
