"""When ``PETAKIT5D_GPU_IO=auto`` writes a result from GPU memory, and the GPU reads' guard.

Pure Python (no CuPy): ``gpu.io`` asks it and feeds it the process's own timings; the tests feed
it stand-in timings. See docs/guide/gpu_io.md ("How auto decides") and decision 0013.

**The write rule** (one ``WriteRule`` per library: cpp-zarr for zarr results, cpp-tiff for LZW
tiff results). For the next result of ``n`` bytes, in seconds:

- ``c``, the CPU way: the result's copy to the host (``n / DOWNLOAD_RATE``) and the CPU writer,
  timed in this process at this thread count (the median of the last ``KEEP``), or before that
  ``n / (threads x PRIOR_CPU_RATE)``: a fast CPU's rate, so that the prior errs toward the CPU
  writer.
- ``g``, the GPU write: timed in this process after the host polled for the result's kernel (the
  median of the last ``KEEP`` that were not a call's first), or from a call's first write less
  the set-up in it (``FIRST_SETUP`` of the one-time prior, at least ``FIRST_FLOOR`` of the time),
  or a prior by compute capability where one was measured (``PRIOR_GPU_RATE``), else unknown.
- ``once``: the GPU writes' one-time cost in a call not yet paid (the library's set-up at a
  call's first GPU write and the release of its buffers at the call's end): ``PRIOR_ONCE`` until
  a first and a steady write were timed, then the lower median of the last ``KEEP`` calls' set-ups
  (a first write less a steady one) plus the lower median of their timed releases (interference
  only makes them longer), at most ``ONCE_CAP`` x ``PRIOR_ONCE``; 0 once the call has written from
  GPU memory, back after a release. Only the release at a decon call's end (``call_end``) times a
  release; it, or ``call_ended`` for a call without a GPU read or write, counts a call; other
  releases (a task's end, the memory check, an out-of-memory path) only mean the next GPU write
  pays its set-up again.
- ``left``: the results the call still has to write, this one included.

From GPU memory when ``left x (c - g) x MARGIN > once``; once the call writes from GPU memory it
stays there while ``g x MARGIN < c`` (until its write takes more than 1.11 times the CPU way;
within a call that has written from GPU memory, ``once`` is 0, so the way back needs ``g < c``).

**Aging** (2026-12-17: one release of 3.9 s on a shared node kept a process on the CPU writer to
its end). Every outermost decon call counts, with or without a GPU read (``call_ended``). A call is
*held* when it wrote nothing from GPU memory and one of its decisions chose the CPU writer only
because of a timing of the one-time cost or of a call's first write: with the prior one-time cost
(and, where the GPU write was estimated from a first write alone, the prior rate of the GPU, or no
estimate), it would have written from GPU memory. After ``KEEP`` held calls (a call that wrote
from GPU memory starts the count again; calls the priors would also send to the CPU writer leave
it as it is) the oldest such timings are dropped (the oldest set-up and release; the first write,
when no steady write was timed, which also allows a new trial). So a one-off slow set-up, release
or first write keeps at most ``KEEP`` calls on the CPU writer that would otherwise have written
from GPU memory, and a cost that is truly high is timed again once in ``KEEP + 1`` such calls.

With ``g`` unknown: the CPU writer, and one trial write from GPU memory per process when a CPU
write was timed, ``TRY_MIN_LEFT`` results or more are left, and the results left could repay the
one-time cost even at the most a GPU write of the library was measured to save:
``left x GAIN_MAX x c x MARGIN > once`` (``GAIN_MAX``: cpp-tiff encodes LZW on the host, so its
GPU write saved at most 22% of the CPU way at 4 and 16 threads, and a quarter is used; at 2
threads it saved about 60-70%, where the gate can only forfeit a trial, so that ``auto`` writes as
``read`` does, never slower than ``off``; cpp-zarr compresses on the GPU, so no bound). The
trial pays the set-up of the call's first GPU write, so its worst case is that set-up plus one
result's difference; the gate keeps it to calls whose results could repay it.
A wrong prior costs at most one result's difference (then the timing replaces it). A wrong timing
of the one-time cost or of a first write (the noise of a shared node) costs at most ``KEEP`` calls
on the CPU writer (aging, above). Without a timing and
a prior the rule is ``read``'s.

**Block tasks** (``plan_write(..., beside=True)``): a batch's write runs on the writer thread
beside the next batch's decon, so its wall time is neither the write's cost nor alone. In a task
of ``BLOCK_MIN_BATCHES`` batches or more on a GPU whose compute capability is in
``BLOCK_BY_PRIOR_CC`` (block tasks timed there: the Titan V and the A100, 4 and 16 CPUs), with
``BLOCK_BY_PRIOR``, ``auto`` writes the batches from GPU memory as ``on`` does, untimed (no host
wait for the batch's kernel): ``on`` was measured no slower than ``off`` there. Shorter tasks
(whose last write and release nothing hides) and other GPUs, the B200 included until its block
tasks are timed, follow the rule above, with its timings. The task's batch count decides, not the
batches left, so a long task never switches midway.

**U2** (decided by the user on 2026-12-10: ``auto`` decides zarr results by the rule, so
``DETERMINISTIC_ZARR`` is False): with it True, ``auto`` would write every zarr result with the
CPU writer (``on`` and ``required`` still from GPU memory), so which zarr chunks carry the GPU
compressor's bytes would never depend on timings. LZW tiff results are the CPU writer's bytes
either way (cpp-tiff's contract), so the rule always decides them.

**The read guard** (``ReadGuard``): cpp-zarr's GPU reads are timed while GPUDirect Storage is in
use (``gds_in_use``: cpp-zarr 1.9.0's rule, ``CPPZARR_GDS`` set to a number not 0, or unset and
the nvidia-fs driver loaded), its stated purpose; other reads are not judged, so slow storage, which
slows a CPU read as much, never turns GPU reads off. When ``GUARD_IN_A_ROW``
in a row take longer than ``GUARD_FACTOR`` x the CPU read's estimate plus ``GUARD_SLACK`` s, the
library's GPU reads go to the CPU for the rest of the process (``gpu.tiff``/``gpu.zarr`` print
one line). The estimate: ``n / (threads x PRIOR_CPU_READ_RATE) + n / DOWNLOAD_RATE`` (the CPU
read and the upload). Bounds for the demo tile at 16 threads: 0.89 s (zarr); a read-ahead beside
the decon took 0.2 s on an A100. A GDS read that crawls trips it.

The constants are measured (2026-12-09 and 2026-12-10), or inferred where marked ``[I]``.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

from petakit5d.core.forks import renew_in_child

# U2 (the user's decision, 2026-12-10: False): True makes ``auto`` write every zarr result with the
# CPU writer (see the module)
DETERMINISTIC_ZARR = False

MARGIN = 0.9  # (the GPU write must save more than once / 0.9 over the results left)
KEEP = 3  # the median of the last KEEP timings
TRY_MIN_LEFT = 3  # the results left for a trial write when no GPU write was timed or has a prior
# the most a library's GPU write saved of the CPU way (download + CPU writer) in the measurements,
# with a margin: cpp-tiff (LZW encoded on the host) 7-22% at 4 and 16 threads (A100 and
# Titan V, 2026-12-10), about 60-70% at 2 threads, where an underestimate only forfeits a
# trial; cpp-zarr (compressed on the GPU) unbounded
GAIN_MAX = {"cppzarr": 1.0, "cpptiff": 0.25}
# the share of PRIOR_ONCE in a call's first write (its set-up; the rest is the release), per
# library: a first write less a steady one, A100 cpp-zarr 0.247-0.259 s (0.71-0.74 of 0.35),
# cpp-tiff 0.24-0.28 s (0.80-0.92 of 0.30); Titan V 0.14 s and 0.10-0.13 s (0.34-0.45). The A100's
# lower ends: on a GPU that sets up faster the trial's estimate is too fast for one more result
# (the next timing corrects it), while too slow an estimate would forfeit the gain for the process
FIRST_SETUP = {"cppzarr": 0.7, "cpptiff": 0.8}
# block tasks of BLOCK_MIN_BATCHES batches or more on these compute capabilities write from GPU
# memory, untimed (see the module): block tasks were timed on the Titan V (7.0) and the A100 (8.0)
BLOCK_BY_PRIOR = True
BLOCK_BY_PRIOR_CC = frozenset({70, 80})
BLOCK_MIN_BATCHES = 3
# plans bridged on the GPU after the trial while its write is not timed yet (a block task's
# overlapped loop plans the next batch before the writer thread has written the trial)
TRIAL_BRIDGE = 1
FIRST_FLOOR = 0.3  # a first write less its set-up counts at least this share of its time
DOWNLOAD_RATE = 8e9  # the result's copy between GPU and host, bytes/s (A100 10.1, Titan V node 7.4)
# the CPU writer's rate per thread, bytes/s: a fast host's (B200 node), so that the prior errs
# toward the CPU writer [I]
PRIOR_CPU_RATE = {"cppzarr": 1.3e9, "cpptiff": 0.35e9}
# the GPU write's rate by compute capability (major * 10 + minor), bytes/s, where measured
# (cpp-zarr's uint16 results, Titan V 1.7 GB/s, A100 5.9, B200 16); none for cpp-tiff (its LZW is
# encoded on the host: the rule times it)
PRIOR_GPU_RATE = {("cppzarr", 70): 1.7e9, ("cppzarr", 80): 5.9e9, ("cppzarr", 100): 16e9}
# a call's one-time cost of GPU writes: the set-up at its first write and the release at its
# end, s (A100: 0.25 s set-up + 0.12-0.19 s release for cpp-zarr; 0.24-0.28 s set-up for cpp-tiff,
# whose buffers are small)
PRIOR_ONCE = {"cppzarr": 0.35, "cpptiff": 0.30}
ONCE_CAP = 3.0  # a timed one-time cost counts at most this many times PRIOR_ONCE
# the read guard: the CPU read's rate per thread, bytes/s (A100 node: cpp-zarr 0.7-0.8, LZW
# 0.36), and its bounds
PRIOR_CPU_READ_RATE = {"cppzarr": 0.7e9, "cpptiff": 0.35e9}
GUARD_FACTOR = 3.0
GUARD_SLACK = 0.3
GUARD_IN_A_ROW = 2

NAMES = {"cppzarr": "zarr results", "cpptiff": "LZW tiff results"}


def _median(v: list[float]) -> float:
    w = sorted(v[-KEEP:])
    return w[len(w) // 2]


def _low_median(v: list[float]) -> float:
    """the lower median of the last KEEP: of two, the smaller (for timings that interference
    only lengthens)"""
    w = sorted(v[-KEEP:])
    return w[(len(w) - 1) // 2]


@dataclass
class Plan:
    """One decision: ``gpu`` (write from GPU memory) and what it was made from (seconds)."""

    gpu: bool
    why: str
    cpu_s: float | None = None
    gpu_s: float | None = None
    once_s: float = 0.0
    left: int = 1
    threads: int = 1
    timed_cpu: bool = False
    trial: bool = False


@dataclass
class WriteRule:
    """The write rule of one library (see the module); thread-safe."""

    lib: str
    cpu: dict[int, list[float]] = field(default_factory=dict)  # threads -> s per byte
    gpu: list[float] = field(default_factory=list)  # s per byte, steady writes
    first: tuple[float, int] | None = None  # (s, bytes) of the last call's first GPU write
    firsts: list[tuple[float, int]] = field(default_factory=list)  # the last KEEP calls' firsts
    releases: list[float] = field(default_factory=list)  # s of the releases after GPU writes
    warm: bool = False  # this call has written from GPU memory (its set-up paid)
    staying: bool = False  # this call writes from GPU memory (stays while g < c)
    tried: bool = False  # the trial write was made
    held: bool = False  # this call chose the CPU writer only because of a timed one-time cost
    held_calls: int = 0  # held calls in a row (aging, see the module)
    bridge: int = 0  # plans left that stay on the GPU while the trial's write is not timed
    said: bool | None = None  # the last decision printed
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # -- the estimates -----------------------------------------------------------------------

    def _cpu_s(self, n: int, threads: int) -> tuple[float, bool]:
        t = self.cpu.get(threads)
        write = _median(t) * n if t else n / (max(1, threads) * PRIOR_CPU_RATE[self.lib])
        return n / DOWNLOAD_RATE + write, bool(t)

    def _gpu_s(self, n: int, cc: int | None) -> float | None:
        if self.gpu:
            return _median(self.gpu) * n
        if self.first is not None:
            s, nb = self.first
            setup = FIRST_SETUP[self.lib] * PRIOR_ONCE[self.lib]
            per = max(s - setup, FIRST_FLOOR * s) / max(1, nb)
            return per * n
        rate = PRIOR_GPU_RATE.get((self.lib, cc)) if cc is not None else None
        return None if rate is None else n / rate

    def _once(self) -> float:
        if self.warm:
            return 0.0
        if self.firsts and self.gpu:
            g = _median(self.gpu)
            setup = _low_median([max(0.0, s - g * nb) for s, nb in self.firsts])
            rel = (
                _low_median(self.releases)
                if self.releases
                else (1 - FIRST_SETUP[self.lib]) * PRIOR_ONCE[self.lib]
            )
            return min(setup + rel, ONCE_CAP * PRIOR_ONCE[self.lib])
        return PRIOR_ONCE[self.lib]

    # -- the decision --------------------------------------------------------------------------

    def plan(self, nbytes: int, threads: int, left: int, cc: int | None) -> Plan:
        """whether the next result of ``nbytes`` is written from GPU memory, with ``threads``
        CPU threads, ``left`` results left in the call (this one included), on a GPU of compute
        capability ``cc`` (None: unknown)"""
        n = max(1, int(nbytes))
        threads = max(1, int(threads))
        left = max(1, int(left))
        with self.lock:
            c, timed = self._cpu_s(n, threads)
            g = self._gpu_s(n, cc)
            once = self._once()
            p = Plan(False, "", c, g, once, left, threads, timed)
            if g is None and self.bridge > 0:
                # (the trial's write is not timed yet: stay on the GPU rather than flip back)
                self.bridge -= 1
                p.gpu = True
                p.why = (
                    f"the first write from GPU memory is not timed yet, {left} result"
                    f"{'s' if left != 1 else ''} left"
                )
            elif g is None:
                repay = left * GAIN_MAX[self.lib] * c * MARGIN > once
                p.trial = p.gpu = timed and left >= TRY_MIN_LEFT and not self.tried and repay
                if p.gpu:
                    self.tried = True
                    self.bridge = TRIAL_BRIDGE
                    p.why = (
                        f"a first write from GPU memory, to time it, against {c:.2f} s by the CPU "
                        f"writer on {threads} threads, {left} results left"
                    )
                else:
                    p.why = (
                        "no GPU write timed yet and none measured on this GPU"
                        + ("" if timed else ", no CPU write timed yet")
                        + f", {left} result{'s' if left != 1 else ''} left"
                        + (
                            f", which could not repay {once:.2f} s of one-time costs"
                            if timed and not repay and not self.tried
                            else ""
                        )
                    )
            else:
                if self.staying:
                    # (on the GPU in this call: stays while g x MARGIN < c, i.e. until its write
                    # takes more than 1 / MARGIN (1.11) times the CPU way)
                    p.gpu = g * MARGIN < c
                else:
                    p.gpu = left * (c - g) * MARGIN > once
                p.why = (
                    f"{g:.2f} s from GPU memory against {c:.2f} s by the CPU writer on {threads} "
                    f"threads{'' if timed else ' (estimated)'}, {left} result"
                    f"{'s' if left != 1 else ''} left, {once:.2f} s of one-time costs"
                )
            held = not p.gpu and g is not None and not self.staying
            if held and self._timed_hold(n, c, left, cc):
                self.held = True
            self.staying = p.gpu and g is not None
            return p

    def _timed_hold(self, n: int, c: float, left: int, cc: int | None) -> bool:
        """whether a CPU decision came from a timing of the one-time cost or of a first write
        alone: with the priors in their place the result would go from GPU memory (or, with no
        prior rate for the GPU, to a trial)"""
        timed_once = bool(self.firsts) and bool(self.gpu)
        from_first = not self.gpu and self.first is not None
        if not (timed_once or from_first):
            return False
        g = _median(self.gpu) * n if self.gpu else None
        if g is None:
            rate = PRIOR_GPU_RATE.get((self.lib, cc)) if cc is not None else None
            if rate is None:
                return True  # (a first write alone, no prior: its aging allows a new trial)
            g = n / rate
        return left * (c - g) * MARGIN > PRIOR_ONCE[self.lib]

    def _age(self) -> None:
        """drop the oldest timings of the one-time cost, and a first write that has no steady one
        (a new trial allowed then)"""
        del self.firsts[:1]
        del self.releases[:1]
        if not self.gpu:
            self.first = None
            self.tried = False

    def changed(self, gpu: bool) -> bool:
        """whether ``gpu`` differs from the last decision printed (and note it)"""
        with self.lock:
            if self.said is gpu:
                return False
            self.said = gpu
            return True

    # -- the timings ---------------------------------------------------------------------------

    def note_cpu(self, nbytes: int, seconds: float, threads: int) -> None:
        """a CPU write of ``nbytes`` with ``threads`` threads took ``seconds``"""
        if nbytes <= 0 or seconds <= 0:
            return
        with self.lock:
            v = self.cpu.setdefault(max(1, int(threads)), [])
            v.append(seconds / nbytes)
            del v[:-KEEP]

    def note_gpu(self, nbytes: int, seconds: float) -> None:
        """a write from GPU memory of ``nbytes`` took ``seconds`` (the result's kernel done)"""
        if nbytes <= 0 or seconds <= 0:
            return
        with self.lock:
            self.bridge = 0
            if not self.warm:
                self.first = (seconds, int(nbytes))
                self.firsts.append(self.first)
                del self.firsts[:-KEEP]
                self.warm = True
            else:
                self.gpu.append(seconds / nbytes)
                del self.gpu[:-KEEP]

    def released(self, seconds: float | None = None, call_end: bool = False) -> None:
        """the library's buffers were given back: the next GPU write pays its set-up again. At a
        decon call's end (``call_end``) the call counts: ``seconds`` is the release's time when
        the call wrote from GPU memory, and a held call counts towards aging (see the module);
        other releases (a task's end, the memory check, out of memory) count nothing"""
        with self.lock:
            if call_end:
                if self.warm:
                    if seconds is not None and seconds >= 0:
                        self.releases.append(seconds)
                        del self.releases[:-KEEP]
                    self.held_calls = 0
                elif self.held:
                    self.held_calls += 1
                    if self.held_calls >= KEEP:
                        self._age()
                        self.held_calls = 0
                # (a call the priors would send to the CPU writer too leaves the run as it is)
                self.held = False
            self.warm = False
            self.staying = False
            self.bridge = 0


@dataclass
class ReadGuard:
    """The GPU reads' guard of one library (see the module); thread-safe."""

    lib: str
    slow: int = 0  # slow reads in a row
    tripped: str = ""  # why the guard sent the reads to the CPU ('' while it hasn't)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def bound(self, nbytes: int, threads: int) -> float:
        """the time above which a GPU read of ``nbytes`` counts as slow, s"""
        n = max(1, int(nbytes))
        est = n / (max(1, int(threads)) * PRIOR_CPU_READ_RATE[self.lib]) + n / DOWNLOAD_RATE
        return GUARD_FACTOR * est + GUARD_SLACK

    def note_gpu(self, nbytes: int, seconds: float, threads: int) -> str:
        """a GPU read of ``nbytes`` took ``seconds``; returns why the reads go to the CPU from
        now on ('' while they stay on the GPU)"""
        b = self.bound(nbytes, threads)
        with self.lock:
            if self.tripped:
                return self.tripped
            if seconds > b:
                self.slow += 1
            else:
                self.slow = 0
            if self.slow >= GUARD_IN_A_ROW:
                self.tripped = (
                    f"{GUARD_IN_A_ROW} GPU reads in a row took longer than {b:.2f} s, "
                    f"{GUARD_FACTOR:g} times a CPU read's estimate plus {GUARD_SLACK:g} s "
                    f"(the last {seconds:.2f} s)"
                )
            return self.tripped

    def off(self) -> bool:
        return bool(self.tripped)


# the process's rules and guards (per library)
_lock = threading.Lock()
_rules: dict[str, WriteRule] = {}
_guards: dict[str, ReadGuard] = {}
# (a forked child starts without them: their locks may be held by a thread that isn't there)
renew_in_child(globals(), _lock=threading.Lock, _rules=dict, _guards=dict)


def rule(lib: str) -> WriteRule:
    with _lock:
        r = _rules.get(lib)
        if r is None:
            r = _rules[lib] = WriteRule(lib)
        return r


def guard(lib: str) -> ReadGuard:
    with _lock:
        g = _guards.get(lib)
        if g is None:
            g = _guards[lib] = ReadGuard(lib)
        return g


# the file the nvidia-fs driver (GPUDirect Storage) makes; cpp-zarr 1.9.0 looks for it
NVIDIA_FS = "/proc/driver/nvidia-fs/version"


def _atoi(s: str) -> int:
    """C's ``atoi``: leading white space, an optional sign, the leading digits; else 0"""
    i, n = 0, len(s)
    while i < n and s[i] in " \t\n\v\f\r":
        i += 1
    sign = 1
    if i < n and s[i] in "+-":
        sign = -1 if s[i] == "-" else 1
        i += 1
    j = i
    while j < n and "0" <= s[j] <= "9":
        j += 1
    return sign * int(s[i:j]) if j > i else 0


def nvidia_fs_loaded() -> bool:
    """whether the nvidia-fs driver is loaded (its version file readable), as cpp-zarr checks"""
    import os

    return os.access(NVIDIA_FS, os.R_OK)


def gds_in_use() -> bool:
    """whether cpp-zarr 1.9.0 reads through cuFile (GPUDirect Storage), by its rule: with
    ``CPPZARR_GDS`` set and not empty, where C's ``atoi`` of it is not 0 ("1", "01", "2", "-1",
    "1.0": on; "0", "yes", "true", "on", "0x1": off); else where the nvidia-fs driver's version
    file is readable. cpp-zarr also needs cuFile to load, which the port can't see (cpp-zarr has
    no call that reports it): without it the guard judges reads that don't use GDS, which only
    costs the guard's protection against slow storage there, never results"""
    import os

    v = os.environ.get("CPPZARR_GDS")
    if v:
        return _atoi(v) != 0
    return nvidia_fs_loaded()


def released(lib: str, seconds: float | None, call_end: bool = False) -> None:
    """``lib``'s buffers were given back (``gpu.io.release``): its rule, if this process has one,
    pays the one-time cost again; ``call_end``: at a decon call's end (see
    ``WriteRule.released``)"""
    with _lock:
        r = _rules.get(lib)
    if r is not None:
        r.released(seconds, call_end)


def call_ended() -> None:
    """an outermost decon call ended without a GPU read or write (so without a release): each
    rule of this process counts it as ``released(None, call_end=True)`` would (a held call ages the
    timings, see ``WriteRule.released``)"""
    with _lock:
        rules = list(_rules.values())
    for r in rules:
        r.released(None, True)


def reset() -> None:
    """forget every timing (a forked child, the tests)"""
    with _lock:
        _rules.clear()
        _guards.clear()


def zarr_by_rule() -> bool:
    """whether ``auto`` decides zarr results by the rule (U2: False writes them on the CPU)"""
    return not DETERMINISTIC_ZARR


def describe(threads: int, cc: int | None) -> dict:
    """the rule's constants and its decisions, from the priors alone, for a 0.9 GB result with 1
    and with 8 results left (the self-test's block)"""
    out: dict = {
        "deterministic_zarr": DETERMINISTIC_ZARR,
        "margin": MARGIN,
        "download_rate": DOWNLOAD_RATE,
        "threads": threads,
        "compute_capability": cc,
        "gds_in_use": gds_in_use(),
    }
    n = 900_000_000
    for lib in ("cppzarr", "cpptiff"):
        d = {
            "prior_cpu_rate_per_thread": PRIOR_CPU_RATE[lib],
            "prior_gpu_rate": PRIOR_GPU_RATE.get((lib, cc)) if cc is not None else None,
            "prior_once_s": PRIOR_ONCE[lib],
            "first_setup_share": FIRST_SETUP[lib],
            # (the guard judges cpp-zarr's reads only, and only while GDS is in use)
            "read_guard_bound_s": (
                round(ReadGuard(lib).bound(n, threads), 3) if lib == "cppzarr" else None
            ),
        }
        for left in (1, 8):
            p = WriteRule(lib).plan(n, threads, left, cc)  # (a new rule: the priors alone)
            if lib == "cppzarr" and DETERMINISTIC_ZARR:
                d[f"left_{left}"] = "CPU writer (zarr results' bytes kept the same, U2)"
            else:
                d[f"left_{left}"] = ("GPU" if p.gpu else "CPU writer") + f": {p.why}"
        out[lib] = d
    return out
