"""``PETAKIT5D_GPU_IO=auto``'s write rule and the GPU reads' guard (``gpu.io_rule``, ``gpu.io``).

Without a GPU: the rule's decisions from fed timings (A100-like at 4 and 16 threads, Titan V-like
at 16, an unknown GPU: the CPU writer, one trial, then either way), one result left, the one-time
cost paid and back after a release, no flapping, a wrong prior corrected after one result, the
modes that bypass it, the read guard, thread safety, U2's switch; then ``decon_file`` and a block
task with stand-in writers and a fake clock (CPU, GPU, GPU, GPU; the CPU's voxels; one printed
line per change). With a GPU (``-m gpu``): ``auto`` gives ``off``'s results whatever mix it
wrote, ``on`` writes every result from GPU memory, the read guard sends reads to the CPU, the
self-test's block.
"""

from __future__ import annotations

import os
import sys
import threading
import types
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_io_helpers as H  # noqa: E402

from petakit5d import io  # noqa: E402
from petakit5d.decon import block as B  # noqa: E402
from petakit5d.decon import file as FR  # noqa: E402
from petakit5d.decon import rl_file as F  # noqa: E402
from petakit5d.gpu import io as gio  # noqa: E402
from petakit5d.gpu import io_rule as R  # noqa: E402
from petakit5d.gpu import tiff as gtiff  # noqa: E402
from petakit5d.gpu import zarr as gzarr  # noqa: E402

TILE = 500 * 1800 * 512 * 2  # (the demo tile's result, bytes)
TITAN_TILE = 128 * 1800 * 512 * 2  # (its first 128 planes: the Titan V cells)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    H.fresh_state(monkeypatch)
    monkeypatch.setattr(R, "DETERMINISTIC_ZARR", False)
    yield
    F.drop_staged()


def _rule(lib="cppzarr", **kw):
    r = R.WriteRule(lib)
    for k, v in kw.items():
        setattr(r, k, v)
    return r


# ---------------------------------------------------------------------------------------------
# the decisions (G5's table of 2.4 and the plan's bounds)
# ---------------------------------------------------------------------------------------------


def test_a100_at_4_threads_writes_from_gpu_memory_from_the_first_file():
    """the A100's prior (5.9 GB/s) against the CPU writer's prior at 4 threads: 8 files gain
    more than the one-time cost, one file does not"""
    r = _rule()
    assert r.plan(TILE, 4, 8, 80).gpu
    assert not _rule().plan(TILE, 4, 1, 80).gpu


def test_a100_at_16_threads_cpu_first_then_gpu_once_the_cpu_writer_is_timed():
    """at 16 threads the fast-host prior makes the CPU writer as fast as the GPU write: the
    first result is the CPU writer's; its time (0.18 s, the A100 node's) then decides for the GPU"""
    r = _rule()
    p = r.plan(TILE, 16, 8, 80)
    assert not p.gpu and not p.timed_cpu
    r.note_cpu(TILE, 0.180, 16)
    p = r.plan(TILE, 16, 7, 80)
    assert p.gpu and p.timed_cpu


def test_titan_v_at_16_threads_stays_on_the_cpu_writer():
    """the Titan V's prior (1.7 GB/s) loses to the CPU writer at 16 threads, timed or not"""
    r = _rule()
    assert not r.plan(TITAN_TILE, 16, 8, 70).gpu
    r.note_cpu(TITAN_TILE, 0.071, 16)
    for left in (7, 6, 5):
        assert not r.plan(TITAN_TILE, 16, left, 70).gpu


def test_titan_v_at_4_threads_writes_from_gpu_memory_after_one_timed_cpu_write():
    r = _rule()
    r.note_cpu(TITAN_TILE, 0.227, 4)
    assert r.plan(TITAN_TILE, 4, 8, 70).gpu


@pytest.mark.parametrize(("gpu_s", "then"), [(0.15, True), (0.9, False)], ids=["fast", "slow"])
def test_unknown_gpu_cpu_then_one_trial_then_either_way(gpu_s, then):
    """no prior for this GPU: the CPU writer until a CPU write was timed, then one trial write
    from GPU memory (3 results or more left), then the trial's time (less its set-up) decides"""
    r = _rule()
    p = r.plan(TILE, 16, 8, 90)
    assert not p.gpu and not p.trial and p.gpu_s is None
    r.note_cpu(TILE, 0.30, 16)
    p = r.plan(TILE, 16, 7, 90)
    assert p.gpu and p.trial
    r.note_gpu(TILE, gpu_s + R.FIRST_SETUP["cppzarr"] * R.PRIOR_ONCE["cppzarr"])
    p = r.plan(TILE, 16, 6, 90)
    assert p.gpu is then and not p.trial


def test_trial_needs_three_results_left_and_happens_once():
    r = _rule()
    r.note_cpu(TILE, 0.30, 16)
    assert not r.plan(TILE, 16, R.TRY_MIN_LEFT - 1, None).gpu
    assert r.plan(TILE, 16, R.TRY_MIN_LEFT, None).trial
    p = r.plan(TILE, 16, 9, None)  # (the trial not timed yet: one plan bridged on the GPU)
    assert p.gpu and not p.trial
    # (no write was timed after it, the write fell back, say: no second trial)
    for left in (8, 7, 6):
        p = r.plan(TILE, 16, left, None)
        assert not p.gpu and not p.trial


def test_trial_in_flight_stays_on_the_gpu_for_one_plan():
    """the overlapped block loop plans the next batch before the trial's write is timed: that
    plan stays on the GPU (no flip back); without a timing after it, the CPU writer"""
    r = _rule()
    r.note_cpu(TILE, 0.30, 16)
    assert r.plan(TILE, 16, 8, None).trial
    p = r.plan(TILE, 16, 7, None)
    assert p.gpu and not p.trial and "not timed yet" in p.why
    p = r.plan(TILE, 16, 6, None)  # (the trial was written by the CPU writer after all)
    assert not p.gpu
    r = _rule()
    r.note_cpu(TILE, 0.30, 16)
    assert r.plan(TILE, 16, 8, None).trial
    r.note_gpu(TILE, 0.15 + 0.245)  # (timed in time: the timing decides)
    p = r.plan(TILE, 16, 7, None)
    assert p.gpu and "not timed yet" not in p.why


TITAN_LZW = 128 * 1800 * 512 * 2  # (a Titan V cell's tile: 236 MB)


@pytest.mark.parametrize(
    ("cpu_s", "left", "trial"),
    [(0.145, 3, False), (0.145, 8, True), (0.643, 3, True), (0.145, 2, False)],
    ids=["16 threads, 3 left", "16 threads, 8 left", "4 threads, 3 left", "16 threads, 2 left"],
)
def test_lzw_trial_only_where_the_results_left_could_repay_the_set_up(cpu_s, left, trial):
    """G7's miss: a 3-file LZW call at 16 threads on a Titan V made its trial on its first file
    and paid the GPU write's set-up (1.06 x off). cpp-tiff's GPU write saves at most GAIN_MAX of
    the CPU way (its LZW is encoded on the host), so 3 results of 0.18 s can't repay 0.30 s;
    8 can, and at 4 threads (0.68 s each) 3 can"""
    r = _rule("cpptiff")
    r.note_cpu(TITAN_LZW, cpu_s, 16)
    p = r.plan(TITAN_LZW, 16, left, 70)
    assert p.trial is trial and p.gpu is trial
    if not trial and left >= R.TRY_MIN_LEFT:
        assert "could not repay" in p.why
    c = TITAN_LZW / R.DOWNLOAD_RATE + cpu_s
    repay = left * R.GAIN_MAX["cpptiff"] * c * R.MARGIN > R.PRIOR_ONCE["cpptiff"]
    assert (left >= R.TRY_MIN_LEFT and repay) is trial


def test_zarr_trial_gate_counts_the_one_time_cost():
    """cpp-zarr compresses on the GPU (GAIN_MAX 1): a trial unless even the whole CPU way of the
    results left is less than the one-time cost"""
    small = 2_000_000
    r = _rule()
    r.note_cpu(small, 0.05, 16)  # (3 x 0.05 x 0.9 < 0.35)
    p = r.plan(small, 16, 3, None)
    assert not p.trial and "could not repay" in p.why
    assert r.plan(small, 16, 8, None).trial  # (8 x 0.05 x 0.9 > 0.35)


def test_first_setup_is_per_library():
    """the trial's estimate subtracts each library's measured set-up share of PRIOR_ONCE"""
    for lib in ("cppzarr", "cpptiff"):
        r = _rule(lib)
        r.note_gpu(TILE, 1.0)
        setup = R.FIRST_SETUP[lib] * R.PRIOR_ONCE[lib]
        assert r._gpu_s(TILE, None) == pytest.approx(max(1.0 - setup, R.FIRST_FLOOR * 1.0))
    assert R.FIRST_SETUP["cpptiff"] != R.FIRST_SETUP["cppzarr"]


def test_no_cpu_timing_and_no_prior_is_reads_behaviour():
    """without a timing and a prior the rule never writes from GPU memory (``read``)"""
    r = _rule()
    for left in (100, 8, 1):
        p = r.plan(TILE, 1, left, None)
        assert not p.gpu and not p.trial


def test_one_result_left_writes_on_the_cpu_unless_the_gain_beats_the_one_time_cost():
    r = _rule()
    r.note_cpu(TILE, 0.585, 4)  # (the A100 node at 4 threads)
    p = r.plan(TILE, 4, 1, 80)
    # (0.70 s against 0.16 s: 0.49 s saved, more than 0.35 s)
    assert p.gpu
    r = _rule()
    r.note_cpu(TILE, 0.30, 4)
    assert not r.plan(TILE, 4, 1, 80).gpu


def test_margin():
    """a gain just above the one-time cost but within the 10% margin: the CPU writer"""
    once = R.PRIOR_ONCE["cppzarr"]
    g = TILE / R.PRIOR_GPU_RATE[("cppzarr", 80)]
    dl = TILE / R.DOWNLOAD_RATE
    # c - g = once / 0.95: within the margin (needs once / 0.9)
    r = _rule()
    r.note_cpu(TILE, g + once / 0.95 - dl, 4)
    assert not r.plan(TILE, 4, 1, 80).gpu
    r = _rule()
    r.note_cpu(TILE, g + once / 0.85 - dl, 4)
    assert r.plan(TILE, 4, 1, 80).gpu


def test_left_counts():
    r = _rule()
    r.note_cpu(TILE, 0.30, 4)
    assert not r.plan(TILE, 4, 1, 80).gpu
    r.released()
    assert r.plan(TILE, 4, 3, 80).gpu


def test_once_paid_in_a_call_and_back_after_a_release():
    r = _rule()
    r.note_cpu(TILE, 0.20, 16)
    one = r.plan(TILE, 16, 1, 80)
    assert not one.gpu and one.once_s == pytest.approx(R.PRIOR_ONCE["cppzarr"])
    r.note_gpu(TILE, 0.40)  # (a write from GPU memory in this call: its set-up paid)
    p = r.plan(TILE, 16, 1, 80)
    assert p.once_s == 0.0 and p.gpu
    r.released(0.15, call_end=True)
    p = r.plan(TILE, 16, 1, 80)
    assert p.once_s > 0 and not p.gpu


def test_once_timed_from_a_first_and_a_steady_write_and_the_release():
    r = _rule()
    r.note_gpu(TILE, 0.40)  # (first: 0.25 s of set-up in it)
    r.note_gpu(TILE, 0.15)
    r.note_gpu(TILE, 0.15)
    r.released(0.10, call_end=True)
    assert r._once() == pytest.approx(0.25 + 0.10)
    assert r._gpu_s(TILE, None) == pytest.approx(0.15)


def test_no_flapping_once_on_the_gpu():
    """a call that writes from GPU memory stays there until the GPU write is more than 10%
    slower than the CPU way; back on the CPU writer it returns only once the GPU write is faster
    again: timings within 10% of each other never flip it"""
    dl = TILE / R.DOWNLOAD_RATE

    def cpu(r, c):  # (the CPU way at c seconds)
        for _ in range(R.KEEP):
            r.note_cpu(TILE, c - dl, 4)

    r = _rule()
    cpu(r, 0.70)
    assert r.plan(TILE, 4, 8, 80).gpu
    r.note_gpu(TILE, 0.40)  # (the call's first)
    r.note_gpu(TILE, 0.20)
    cpu(r, 0.20 / 1.05)  # (the GPU write 5% slower)
    assert r.plan(TILE, 4, 6, 80).gpu
    cpu(r, 0.20 / 1.2)  # (20% slower)
    assert not r.plan(TILE, 4, 5, 80).gpu
    cpu(r, 0.20 / 1.05)  # (5% slower again: stays on the CPU writer)
    assert not r.plan(TILE, 4, 4, 80).gpu
    cpu(r, 0.25)  # (faster)
    assert r.plan(TILE, 4, 3, 80).gpu
    # (a new call, after a release, decides afresh with the one-time cost)
    r.released(0.15, call_end=True)
    assert not r.plan(TILE, 4, 2, 80).gpu


def test_a_wrong_prior_is_corrected_after_one_result():
    """the A100's prior says the GPU write is fast; the process times it slow: the next result is
    the CPU writer's"""
    r = _rule()
    r.note_cpu(TILE, 0.585, 4)
    assert r.plan(TILE, 4, 8, 80).gpu
    r.note_gpu(TILE, 2.0)  # (the call's first: set-up and a slow write)
    assert not r.plan(TILE, 4, 7, 80).gpu


def _first_call_with_a_slow_release(r, release_s):
    """a call that wrote 3 results from GPU memory (first 0.40 s, steady 0.16 s: 0.24 s of
    set-up) and whose release at its end took ``release_s``"""
    r.note_gpu(TILE, 0.40)
    r.note_gpu(TILE, 0.16)
    r.note_gpu(TILE, 0.16)
    r.released(release_s, call_end=True)


def _call(r, release_s, *, results=4, slow_first=0.0, task_end=True, cc=80):
    """one decon call as gpu.io drives the rule (A100-like: the CPU way 0.29 s a result, a steady
    GPU write 0.13 s, 0.24 s of set-up in a call's first one, plus ``slow_first``), its release at
    the call's end (``release_s`` when it wrote from GPU memory), then a task's end; the GPU
    writes made"""
    gpu = 0
    for left in range(results, 0, -1):
        if r.plan(TILE, 4, left, cc).gpu:
            first = not r.warm
            r.note_gpu(TILE, 0.13 + ((0.24 + slow_first) if first else 0.0))
            gpu += 1
        else:
            r.note_cpu(TILE, 0.29 - TILE / R.DOWNLOAD_RATE, 4)
    r.released(release_s if gpu else 0.01, call_end=True)
    if task_end:
        r.released(0.01)  # (the task's end: the runner's release, after the call's)
    return gpu


@pytest.mark.parametrize("task_end", [True, False], ids=["tasks", "one process"])
def test_a_normal_release_writes_every_call_from_gpu_memory(task_end):
    r = _rule()
    assert [_call(r, 0.12, task_end=task_end) for _ in range(8)] == [4] * 8
    assert len(r.releases) == R.KEEP  # (timings kept over the tasks' ends)


@pytest.mark.parametrize("slow", ["release", "set-up"])
@pytest.mark.parametrize("task_end", [True, False], ids=["tasks", "one process"])
def test_a_consistently_slow_one_time_cost_is_learned(task_end, slow):
    """a release of 0.8 s, or a set-up 0.8 s longer, in every call (a one-time cost of about
    1.1 s against 0.58 s of gain): the CPU writer from the second call on, as 1.0.0rc2 learned
    it, the cost timed again once in KEEP + 1 calls, never alternating; the tasks' ends change
    nothing"""
    r = _rule()
    rel, first = (0.80, 0.0) if slow == "release" else (0.12, 0.80)
    seq = [_call(r, rel, slow_first=first, task_end=task_end) for _ in range(9)]
    # (a slow set-up: the call's first write alone times the GPU write, too slow for the rest)
    n = 4 if slow == "release" else 1
    assert seq == [n, 0, 0, 0, n, 0, 0, 0, n], seq


def test_aging_drops_the_oldest_timings():
    """the oldest set-up and release; a first write with no steady one, and the trial again"""
    r = _rule()
    _first_call_with_a_slow_release(r, 0.5)
    _first_call_with_a_slow_release(r, 0.6)
    r._age()
    assert len(r.firsts) == 1 and r.releases == [0.6] and r.first is not None
    r = _rule()
    r.note_gpu(TILE, 3.4)
    r.tried = True
    r._age()
    assert r.first is None and not r.tried


def test_cpu_calls_the_timings_did_not_decide_keep_them():
    """calls of one result (the gain never repays even the prior one-time cost): the CPU writer
    whatever the timings, so they are not aged"""
    r = _rule()
    _first_call_with_a_slow_release(r, 0.8)
    for _ in range(2 * R.KEEP):
        _call(r, 0.8, results=1)
    assert r.releases == [0.8] and len(r.firsts) == 1 and r.held_calls == 0


def test_a_call_that_writes_from_gpu_memory_ends_a_run_of_held_calls():
    r = _rule()
    r.held_calls = R.KEEP - 1
    _first_call_with_a_slow_release(r, 0.12)
    assert r.held_calls == 0


@pytest.mark.parametrize("task_end", [True, False], ids=["tasks", "one process"])
def test_one_slow_release_ages_out(task_end):
    """the A100 file cell of 2026-12-17 on a shared node: one release of 3.9 s (the one-time cost
    then 3.88 s), then normal ones. Capped at 3 x the prior, it holds KEEP calls on the CPU writer
    (1.0.0rc2: every later call of the process), then the process is back on the GPU writer"""
    r = _rule()
    seq = [_call(r, 3.9 if k == 0 else 0.12, task_end=task_end) for k in range(8)]
    assert seq == [4, 0, 0, 0, 4, 4, 4, 4], seq


@pytest.mark.parametrize("cc", [80, None], ids=["prior rate", "no prior"])
@pytest.mark.parametrize("task_end", [True, False], ids=["tasks", "one process"])
def test_one_slow_first_write_ages_out(task_end, cc):
    """a call's first GPU write 3 s slower once (its set-up on a shared node): the GPU write is
    estimated from it while no steady write was timed, so the call's other results and KEEP calls
    go to the CPU writer; then the first write is forgotten (the GPU's prior rate decides, or a
    new trial) and the process is back on the GPU writer (1.0.0rc2: never)"""
    r = _rule()
    seq = [_call(r, 0.12, slow_first=3.0 if k == 0 else 0.0, task_end=task_end, cc=cc)
           for k in range(8)]  # fmt: skip
    assert seq[:4] == [1, 0, 0, 0], seq
    assert all(g >= 3 for g in seq[4:]), seq


@pytest.mark.parametrize("pattern", [(4, 1), (4, 4, 1)], ids=["4,1", "4,4,1"])
def test_one_slow_release_ages_out_between_calls_of_one_result(pattern):
    """calls of 4 results and of 1 (which the priors send to the CPU writer too) in turn, after
    one 3.9 s release: the 1-result calls don't start the count again, so after 3 held 4-result
    calls the process writes them from GPU memory again (1.0.0rc2 and round 3: never)"""
    r = _rule()
    _call(r, 3.9)
    seq = [(_call(r, 0.12, results=n), n) for _ in range(4) for n in pattern]
    fours = [g for g, n in seq if n == 4]
    assert fours[:3] == [0, 0, 0] and all(g == 4 for g in fours[3:]), seq
    assert all(g == 0 for g, n in seq if n == 1), seq


def test_calls_without_a_gpu_read_or_release_count_too(monkeypatch):
    """after one 3.9 s release, calls that read on the CPU (no GPU read or write, so no release
    at their end): releases_after counts them (io_rule.call_ended), so they age the timing"""
    r = R.rule("cppzarr")
    _first_call_with_a_slow_release(r, 3.9)

    @gio.releases_after
    def call():
        gpu = 0
        for left in range(4, 0, -1):
            if r.plan(TILE, 4, left, 80).gpu:
                r.note_gpu(TILE, 0.13 + (0.24 if not r.warm else 0.0))
                gio.counted()
                gpu += 1
            else:
                r.note_cpu(TILE, 0.29 - TILE / R.DOWNLOAD_RATE, 4)
        return gpu

    monkeypatch.setattr(gio, "release", lambda call_end=False: r.released(0.12, call_end))
    assert [call() for _ in range(6)] == [0, 0, 0, 4, 4, 4]


def test_releases_other_than_a_calls_end_count_nothing():
    """a task's end, the memory check or an out-of-memory path: the set-up is paid again, but
    no release is timed and no call is counted"""
    r = _rule()
    _first_call_with_a_slow_release(r, 0.8)
    for _ in range(10):
        r.plan(TILE, 4, 4, 80)
        r.released(0.01)
    assert r.releases == [0.8] and len(r.firsts) == 1 and r.held_calls == 0


def test_one_time_cost_takes_the_lower_median_of_its_timings():
    """two calls' releases, a normal one and a slow one: the lower one counts (interference only
    lengthens them), so the process stays on the GPU writer"""
    r = _rule()
    _first_call_with_a_slow_release(r, 0.12)
    _first_call_with_a_slow_release(r, 3.9)
    p = r.plan(TILE, 4, 4, 80)
    assert p.once_s == pytest.approx(0.24 + 0.12) and p.gpu


def test_one_time_cost_takes_the_lower_median_of_the_set_ups():
    """two calls' first writes, a normal one (0.24 s of set-up) and a slow one (3 s): the lower
    set-up counts"""
    r = _rule()
    _first_call_with_a_slow_release(r, 0.12)
    r.note_gpu(TILE, 3.16)  # (the next call's first write: 3 s of set-up)
    r.note_gpu(TILE, 0.16)
    r.released(0.12, call_end=True)
    p = r.plan(TILE, 4, 4, 80)
    assert p.once_s == pytest.approx(0.24 + 0.12) and p.gpu


def test_the_cap_bounds_a_timed_one_time_cost():
    r = _rule()
    _first_call_with_a_slow_release(r, 3.9)
    p = r.plan(TILE, 4, 4, 80)
    assert p.once_s == pytest.approx(R.ONCE_CAP * R.PRIOR_ONCE["cppzarr"]) and not p.gpu


def test_cpu_timings_are_kept_per_thread_count():
    r = _rule()
    r.note_cpu(TILE, 2.0, 4)
    c16, timed16 = r._cpu_s(TILE, 16)
    c4, timed4 = r._cpu_s(TILE, 4)
    assert timed4 and not timed16 and c4 > c16


def test_median_of_the_last_three():
    r = _rule()
    for s in (9.0, 0.3, 0.2, 0.4):
        r.note_cpu(1000, s, 4)
    assert r.cpu[4] == pytest.approx([0.3e-3, 0.2e-3, 0.4e-3])
    assert r._cpu_s(1000, 4)[0] == pytest.approx(1000 / R.DOWNLOAD_RATE + 0.3)


def test_lzw_tiff_has_no_gpu_prior_and_times_its_way():
    r = _rule("cpptiff")
    assert r._gpu_s(TILE, 80) is None
    r.note_cpu(TILE, 1.82, 4)
    assert r.plan(TILE, 4, 8, 80).trial
    r.note_gpu(TILE, 1.74)
    r.note_gpu(TILE, 1.50)
    assert r.plan(TILE, 4, 6, 80).gpu  # (the A100 at 4 threads: 1.50 against 1.94)


def test_bad_timings_are_ignored():
    r = _rule()
    r.note_cpu(0, 1.0, 4)
    r.note_cpu(100, -1.0, 4)
    r.note_gpu(0, 1.0)
    r.note_gpu(100, 0.0)
    assert r.cpu == {} and r.gpu == [] and r.first is None


def test_thread_safety():
    """the block task's writer thread notes while the task's thread plans"""
    r = _rule()
    errors = []

    def note():
        try:
            for k in range(2000):
                r.note_cpu(TILE, 0.2 + (k % 7) * 0.01, 16)
                r.note_gpu(TILE, 0.15 + (k % 5) * 0.01)
                if k % 100 == 0:
                    r.released(0.1, call_end=k % 200 == 0)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    def plan():
        try:
            for k in range(2000):
                r.plan(TILE, 16, 1 + k % 9, 80)
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=f) for f in (note, plan, note, plan)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert errors == []
    assert len(r.cpu[16]) <= R.KEEP and len(r.gpu) <= R.KEEP and len(r.releases) <= R.KEEP


# ---------------------------------------------------------------------------------------------
# the read guard
# ---------------------------------------------------------------------------------------------


def test_read_guard_bound_for_the_demo_tile():
    g = R.ReadGuard("cppzarr")
    b = g.bound(TILE, 16)
    est = TILE / (16 * R.PRIOR_CPU_READ_RATE["cppzarr"]) + TILE / R.DOWNLOAD_RATE
    assert b == pytest.approx(R.GUARD_FACTOR * est + R.GUARD_SLACK)
    assert 0.6 < b < 1.0


def test_read_guard_trips_after_two_slow_reads_in_a_row_only():
    g = R.ReadGuard("cppzarr")
    b = g.bound(TILE, 16)
    assert g.note_gpu(TILE, b * 2, 16) == ""  # (one slow read)
    assert g.note_gpu(TILE, 0.2, 16) == ""  # (a read-ahead beside the decon: resets)
    assert g.note_gpu(TILE, b * 2, 16) == ""
    why = g.note_gpu(TILE, b * 2, 16)
    assert why and "2 GPU reads in a row" in why and g.off()
    assert g.note_gpu(TILE, 0.01, 16) == why  # (stays off)


def test_read_guard_never_trips_on_reads_beside_a_decon():
    """the GPU read-ahead beside the decon (0.19-0.2 s for the demo tile on the A100; the first
    read of a call 0.46 s with its set-up): far below the bound"""
    g = R.ReadGuard("cppzarr")
    for s in [0.46, *([0.2] * 50)]:
        assert g.note_gpu(TILE, s, 16) == ""
    g = R.ReadGuard("cpptiff")
    for s in [0.46, *([0.24] * 50)]:
        assert g.note_gpu(TILE, s, 4) == ""


# (CPPZARR_GDS's value -> whether cpp-zarr 1.9.0 turns GDS on: C's atoi of it is not 0; None:
# unset)
_GDS_ENV = {
    "1": True, "01": True, "2": True, "-1": True, "1.0": True, " 1": True, "+3x": True,
    "0": False, " 0 ": False, "yes": False, "true": False, "on": False, "off": False,
    "no": False, "0x1": False, "  ": False, "-": False,
}  # fmt: skip


@pytest.mark.parametrize("driver", [True, False], ids=["driver", "no driver"])
@pytest.mark.parametrize("env", [*_GDS_ENV, "", None])
def test_gds_in_use_follows_cpp_zarrs_rule(tmp_path, monkeypatch, env, driver):
    """cpp-zarr 1.9.0: CPPZARR_GDS set and not empty decides by C's atoi (not 0: on), whatever
    the driver; unset or empty, the nvidia-fs driver's version file (readable) decides"""
    fs = tmp_path / "version"
    if driver:
        fs.write_text("v2.20\n")
    monkeypatch.setattr(R, "NVIDIA_FS", str(fs))
    if env is None:
        monkeypatch.delenv("CPPZARR_GDS", raising=False)
    else:
        monkeypatch.setenv("CPPZARR_GDS", env)
    want = _GDS_ENV[env] if env else driver
    assert R.gds_in_use() is want
    assert R.nvidia_fs_loaded() is driver


@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="chmod(0) leaves the file readable (Windows, root); the nvidia-fs driver is Linux's",
)
def test_nvidia_fs_version_file_must_be_readable(tmp_path, monkeypatch):
    fs = tmp_path / "version"
    fs.write_text("v2.20\n")
    fs.chmod(0)
    monkeypatch.setattr(R, "NVIDIA_FS", str(fs))
    monkeypatch.delenv("CPPZARR_GDS", raising=False)
    try:
        assert not R.nvidia_fs_loaded() and not R.gds_in_use()
    finally:
        fs.chmod(0o600)


@pytest.mark.parametrize(
    ("text", "value"),
    [("12", 12), ("  -7z", -7), ("+0", 0), ("", 0), ("x1", 0), ("\t\n 42", 42), ("- 1", 0),
     ("007", 7), ("1e3", 1)],
)  # fmt: skip
def test_atoi_is_cs(text, value):
    assert R._atoi(text) == value


@pytest.mark.parametrize("mode", ["auto", "on", "read"])
def test_read_guard_judges_only_cpp_zarr_reads_through_gds(monkeypatch, mode):
    """slow storage slows a CPU read as much: without GPUDirect Storage, and for cpp-tiff
    always, no GPU read is judged, however slow"""
    monkeypatch.setenv("PETAKIT5D_GPU_IO", mode)
    monkeypatch.setattr(R, "gds_in_use", lambda: False)
    for _ in range(5):
        gio.read_timed(gzarr, "cppzarr", TILE, 100.0, 8)
    monkeypatch.setattr(R, "gds_in_use", lambda: True)
    for _ in range(5):
        gio.read_timed(gtiff, "cpptiff", TILE, 100.0, 8)
    assert gzarr._off == "" and gtiff._off == "" and R._guards == {}
    gio.read_timed(gzarr, "cppzarr", TILE, 100.0, 8)
    gio.read_timed(gzarr, "cppzarr", TILE, 100.0, 8)
    assert "GPU reads in a row" in gzarr._off


def test_read_timed_turns_the_librarys_reads_off_with_one_line(monkeypatch, capsys):
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "auto")
    monkeypatch.setattr(R, "gds_in_use", lambda: True)
    b = R.guard("cppzarr").bound(TILE, 8)
    gio.read_timed(gzarr, "cppzarr", TILE, b + 1, 8)
    assert gzarr._off == ""
    gio.read_timed(gzarr, "cppzarr", TILE, b + 1, 8)
    assert "GPU reads in a row" in gzarr._off and gtiff._off == ""
    out = capsys.readouterr().out
    assert out.count("Zarr files are read on the CPU") == 1 and "GPU reads in a row" in out
    gio.read_timed(gzarr, "cppzarr", TILE, b + 1, 8)
    assert capsys.readouterr().out == ""


def test_read_guard_is_off_under_required(monkeypatch):
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    monkeypatch.setattr(R, "gds_in_use", lambda: True)
    for _ in range(5):
        gio.read_timed(gzarr, "cppzarr", TILE, 100.0, 8)
    assert gzarr._off == "" and R._guards == {}


# ---------------------------------------------------------------------------------------------
# the modes and the printed line
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("mode", "want"), [("on", True), ("required", True), ("read", False),
                                            ("off", False)])  # fmt: skip
def test_modes_other_than_auto_bypass_the_rule(monkeypatch, mode, want):
    monkeypatch.setenv("PETAKIT5D_GPU_IO", mode)
    for lib in ("cppzarr", "cpptiff"):
        assert gio.plan_write(lib, TILE, 16, 1) is want
    assert R._rules == {}


def test_on_is_a_mode(monkeypatch):
    monkeypatch.setenv("PETAKIT5D_GPU_IO", " ON ")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert gio.mode() == "on" and gio.writes_on()
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "read")
    assert not gio.writes_on()
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "nope")
    with pytest.warns(gio.GPUIOSettingWarning, match="'on'"):
        assert gio.mode() == "auto"


def test_write_usable_takes_on(monkeypatch):
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "on")
    assert "switched off" not in gzarr.write_usable()[1]
    assert "switched off" not in gtiff.write_usable("lzw")[1]
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "read")
    assert "switched off" in gzarr.write_usable()[1]


def test_line_printed_at_the_first_decision_and_at_each_change(monkeypatch, capsys):
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "auto")
    monkeypatch.setattr(gio, "_cc", lambda: 80)
    assert not gio.plan_write("cppzarr", TILE, 16, 8)
    out = capsys.readouterr().out
    assert out.count("GPU I/O:") == 1 and "zarr results are written by the CPU writer" in out
    assert "PETAKIT5D_GPU_IO=on, read or off overrides" in out and "8 results left" in out
    assert not gio.plan_write("cppzarr", TILE, 16, 7)
    assert capsys.readouterr().out == ""
    R.rule("cppzarr").note_cpu(TILE, 0.18, 16)
    assert gio.plan_write("cppzarr", TILE, 16, 6)
    out = capsys.readouterr().out
    assert out.count("GPU I/O:") == 1 and "written from GPU memory" in out
    # (the other library: a line of its own)
    assert not gio.plan_write("cpptiff", TILE, 16, 6)
    assert "LZW tiff results are written by the CPU writer" in capsys.readouterr().out


@pytest.mark.parametrize("cc", [70, 80])
def test_block_tasks_of_3_batches_or_more_on_7_0_and_8_0_by_prior(monkeypatch, capsys, cc):
    """a batch of a block task of 3 batches or more (beside=True) on a GPU of compute capability
    7.0 or 8.0, where block tasks were timed: from GPU memory, one line, no plan of the rule
    (nothing timed, no trial), whatever the batches left (the task's count decides)"""
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "auto")
    monkeypatch.setattr(gio, "_cc", lambda: cc)
    assert gio.beside_by_prior("cppzarr", 3) and gio.beside_by_prior("cppzarr", 20)
    assert not gio.beside_by_prior("cpptiff", 20)
    for left in (4, 3, 2, 1):
        assert gio.plan_write("cppzarr", TILE, 16, left, beside=True, batches=4)
    out = capsys.readouterr().out
    assert out.count("GPU I/O:") == 1 and "a block task of 4 batches" in out
    assert f"compute capability {cc // 10}.{cc % 10}" in out
    r = R.rule("cppzarr")
    assert not r.tried and r.cpu == {} and r.staying is False and r.first is None


@pytest.mark.parametrize("batches", [1, 2])
@pytest.mark.parametrize("cc", [70, 80])
def test_block_tasks_of_1_or_2_batches_follow_the_timed_rule(monkeypatch, capsys, cc, batches):
    """a short block task's last write and release are hidden by nothing: the rule decides (the
    A100's prior at 16 threads: the CPU writer for one or two results)"""
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "auto")
    monkeypatch.setattr(gio, "_cc", lambda: cc)
    assert not gio.beside_by_prior("cppzarr", batches)
    got = [gio.plan_write("cppzarr", TILE, 16, batches - k, beside=True, batches=batches)
           for k in range(batches)]  # fmt: skip
    assert got == [False] * batches
    out = capsys.readouterr().out
    assert "a block task of" not in out and "by the CPU writer" in out


def test_block_tasks_on_10_0_follow_the_timed_rule(monkeypatch):
    """the B200 (10.0): its block tasks were not timed, so the rule decides even for long tasks
    (its prior rate is used by the rule, not as a block bound)"""
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "auto")
    monkeypatch.setattr(gio, "_cc", lambda: 100)
    assert not gio.beside_by_prior("cppzarr", 20)
    gio.plan_write("cppzarr", TILE, 16, 20, beside=True, batches=20)
    assert R.rule("cppzarr").said is not None  # (the rule planned)
    for cc in (75, 86, 90, None):
        monkeypatch.setattr(gio, "_cc", lambda cc=cc: cc)
        assert not gio.beside_by_prior("cppzarr", 20)


def test_block_by_prior_off_and_u2_come_first(monkeypatch):
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "auto")
    monkeypatch.setattr(gio, "_cc", lambda: 80)
    monkeypatch.setattr(R, "BLOCK_BY_PRIOR", False)
    assert not gio.beside_by_prior("cppzarr", 20)
    assert not gio.plan_write("cppzarr", TILE, 16, 4, beside=True, batches=20)  # (the rule)
    monkeypatch.setattr(R, "BLOCK_BY_PRIOR", True)
    monkeypatch.setattr(R, "DETERMINISTIC_ZARR", True)
    assert not gio.plan_write("cppzarr", TILE, 4, 4, beside=True, batches=20)  # (U2 first)


def test_block_write_untimed_by_prior(monkeypatch):
    """the block task's write is untimed (no host wait) only where its batches go by prior"""
    seen = []
    monkeypatch.setattr(gio, "write_region", lambda *a: seen.append(a[-1]) or True)
    monkeypatch.setattr(gzarr, "_write_off", "")
    g = B._GPUIO(False, "omw", 2, True)
    for cc, batches, timed in ((80, 4, False), (70, 3, False), (80, 2, True), (90, 4, True),
                               (100, 20, True)):  # fmt: skip
        g.batches = batches
        monkeypatch.setattr(gio, "_cc", lambda cc=cc: cc)
        assert g.write(object(), "x.zarr", (0, 0, 0, 1, 1, 1), 4)
        assert seen[-1] is timed, (cc, batches)


def test_block_host_fallback_waits_by_polling():
    """the writer thread's host copy of a batch (when the GPU write can't run) waits for the
    batch's kernel by polling, not in cudaEventSynchronize"""
    ev = _Event(5)

    class R_:
        done = ev

        def host(self):
            return "host copy"

    g = B._GPUIO(False, "omw", 2, True)
    assert g.host(R_()) == "host copy" and ev.polls < 0


def test_staged_download_waits_by_polling_off_the_main_thread(monkeypatch):
    """rl_gpu's staged download: blocking on the main thread (the decon's own), polling on a
    writer thread"""
    from petakit5d.decon import rl_gpu

    polled = []
    monkeypatch.setattr(gio, "_wait_done", lambda ev: polled.append(threading.current_thread()))

    class Ev:
        synced = 0

        def synchronize(self):
            Ev.synced += 1

    rl_gpu._wait_piece(Ev())
    assert Ev.synced == 1 and polled == []
    t = threading.Thread(target=rl_gpu._wait_piece, args=(Ev(),), name="pk5d-decon-write_0")
    t.start()
    t.join()
    assert Ev.synced == 1 and len(polled) == 1 and polled[0].name == "pk5d-decon-write_0"


class _Event:
    def __init__(self, polls):
        self.polls = polls

    @property
    def done(self):
        self.polls -= 1
        return self.polls < 0

    def synchronize(self):
        raise AssertionError("the host must not block in cudaEventSynchronize")


class _StatusEvent:
    """an event as CuPy's: ``done`` is ``eventQuery(ptr) == 0``, so False for an error too; its
    status goes through ``statuses``, one a poll (the last one stays)"""

    ptr = 1234

    def __init__(self, statuses):
        self.statuses, self.polls, self.synced = list(statuses), 0, 0

    @property
    def status(self):
        return self.statuses[min(self.polls, len(self.statuses) - 1)]

    @property
    def done(self):
        return self.status == 0

    def synchronize(self):
        self.synced += 1
        assert self.status != 600, "blocked in cudaEventSynchronize while the kernel ran"
        if self.status != 0:
            raise RuntimeError(f"cudaError {self.status}")


def _poll(monkeypatch, ev):
    """CuPy's runtime answering for ``ev``, and sleeps that move its status on: a poll that
    wouldn't end fails after 100"""

    def sleep(s):
        assert 0 < s <= 0.001
        ev.polls += 1
        assert ev.polls < 100, "the poll never ends"

    runtime = types.SimpleNamespace(eventQuery=lambda ptr: ev.status if ptr == ev.ptr else 400)
    cuda = types.SimpleNamespace(runtime=runtime)
    monkeypatch.setitem(sys.modules, "cupy", types.SimpleNamespace(cuda=cuda))
    clock = types.SimpleNamespace(sleep=sleep, perf_counter=lambda: 0.0)
    monkeypatch.setattr(gio, "time", clock)


def test_the_polling_wait_ends_when_the_kernel_is_done(monkeypatch):
    ev = _StatusEvent([600, 600, 0])
    _poll(monkeypatch, ev)
    gio._wait_done(ev)
    assert ev.polls == 2 and ev.synced == 0


@pytest.mark.parametrize("status", [400, 700, 719, 999])
@pytest.mark.parametrize("before", [0, 2], ids=["at once", "later"])
def test_the_polling_wait_raises_a_cuda_error(monkeypatch, status, before):
    """CuPy's Event.done never says that a kernel failed (False for ever): the wait raises the
    error, as a blocking wait does, instead of polling until the job's time limit"""
    ev = _StatusEvent([600] * before + [status])
    _poll(monkeypatch, ev)
    with pytest.raises(RuntimeError, match=f"cudaError {status}"):
        gio._wait_done(ev)
    assert ev.polls == before and ev.synced == 1


def test_a_cuda_error_in_the_wait_fails_the_callers(monkeypatch):
    """the write rule's wait, a block task's host copy and the staged download off the main
    thread all raise it; the write is not called"""
    from petakit5d.decon import rl_gpu

    monkeypatch.setenv("PETAKIT5D_GPU_IO", "auto")
    ev = _StatusEvent([600, 719])
    _poll(monkeypatch, ev)
    r = gio.DeviceResult(H.FakeArray(np.zeros((4, 4, 4), np.uint16)), ev)
    called = []
    with pytest.raises(RuntimeError, match="cudaError 719"):
        gio._gpu_write(r, lambda: called.append(1), None, gzarr, "cppzarr")
    assert called == [] and gio._lost == []
    ev.polls = 0
    with pytest.raises(RuntimeError, match="cudaError 719"):
        B._GPUIO(False, "omw", 2, True).host(r)
    ev.polls = 0
    assert "cudaError 719" in str(_in_thread(lambda: rl_gpu._wait_piece(ev)))


def test_the_polling_wait_takes_an_event_without_a_handle(monkeypatch):
    """a stand-in without ``ptr`` is only polled"""
    ev = _Event(3)
    _poll(monkeypatch, _StatusEvent([719]))
    monkeypatch.setattr(gio, "time", types.SimpleNamespace(sleep=lambda s: None))
    gio._wait_done(ev)
    assert ev.polls < 0


def _in_thread(fn, seconds=20):
    """the error of ``fn`` run on a worker thread (None without one); fails if it doesn't end"""
    got = []

    def run():
        try:
            fn()
        except Exception as e:  # noqa: BLE001 (the test's)
            got.append(e)

    t = threading.Thread(target=run, daemon=True, name="pk5d-decon-write_0")
    t.start()
    t.join(seconds)
    assert not t.is_alive(), f"still waiting after {seconds} s"
    return got[0] if got else None


def test_gpu_write_waits_by_polling_and_times_the_write_alone(monkeypatch):
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "auto")
    clock = _Clock()
    monkeypatch.setattr(gio, "time", types.SimpleNamespace(
        perf_counter=clock.perf_counter, sleep=lambda s: clock.advance(s)))  # fmt: skip
    r = gio.DeviceResult(H.FakeArray(np.zeros((4, 4, 4), np.uint16)), _Event(20))
    r.nbytes = TILE

    def call():
        clock.advance(0.2)

    assert gio._gpu_write(r, call, None, gzarr, "cppzarr")
    assert r.done.polls < 0  # (waited for the event)
    assert R.rule("cppzarr").first == (pytest.approx(0.2), TILE)  # (the wait not in the timing)
    # untimed: no wait, no timing
    r2 = gio.DeviceResult(H.FakeArray(np.zeros((4, 4, 4), np.uint16)), _Event(5))
    r2.nbytes = TILE
    monkeypatch.setattr(R, "_rules", {})
    assert gio._gpu_write(r2, call, None, gzarr, "cppzarr", timed=False)
    assert r2.done.polls == 5 and R._rules == {}


def test_results_left_is_per_thread_and_nests():
    assert gio.left() == 1
    seen = []
    with gio.results_left(5):
        assert gio.left() == 5
        t = threading.Thread(target=lambda: seen.append(gio.left()))
        t.start()
        t.join()
        with gio.results_left(2):
            assert gio.left() == 2
        assert gio.left() == 5
    assert gio.left() == 1 and seen == [1]


def test_cpu_writes_are_timed_in_auto_only_and_for_uint16_volumes(monkeypatch):
    monkeypatch.setenv("PETAKIT5D_GPU_IO_MIN_BYTES", "1000")
    big = np.zeros((10, 10, 10), np.uint16)
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "on")
    gio.note_cpu_write("cppzarr", big, 0.1, 4)
    assert R._rules == {}
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "auto")
    for a in (big.astype(np.float32), big[0], np.zeros((4, 5, 6), np.uint16)):
        gio.note_cpu_write("cppzarr", a, 0.1, 4)
    assert R._rules == {}
    gio.note_cpu_write("cppzarr", big, 0.1, 4)
    assert R.rule("cppzarr").cpu[4] == [pytest.approx(0.1 / 2000)]
    monkeypatch.setattr(gio, "_forked", True)
    gio.note_cpu_write("cppzarr", big, 0.1, 4)
    assert len(R.rule("cppzarr").cpu[4]) == 1


def test_release_tells_the_rule(monkeypatch):
    import cpptiff

    monkeypatch.setattr(cpptiff, "gpu_release_buffers", lambda: None, raising=False)
    r = R.rule("cpptiff")
    r.note_gpu(TILE, 0.5)
    assert r.warm
    assert gio.release()  # (a task's end, the memory check: no timing, no call counted)
    assert not r.warm and r.releases == []
    r.note_gpu(TILE, 0.5)
    assert gio.release(call_end=True)  # (a decon call's end: timed)
    assert not r.warm and len(r.releases) == 1


def test_a_decon_calls_end_release_is_timed_and_counted(monkeypatch):
    """releases_after (an outermost decon call's end) releases with call_end: the rule times the
    release of a call that wrote from GPU memory and counts a held call"""
    import cpptiff

    monkeypatch.setattr(cpptiff, "gpu_release_buffers", lambda: None, raising=False)
    r = R.rule("cpptiff")

    @gio.releases_after
    def call(write):
        gio.counted()  # (a GPU read or write in the call)
        if write:
            r.note_gpu(TILE, 0.5)
        else:
            r.held = True

    call(True)
    assert not r.warm and len(r.releases) == 1
    call(False)
    assert r.held_calls == 1 and not r.held


# ---------------------------------------------------------------------------------------------
# U2: zarr results by the CPU writer in auto, if the user chooses so
# ---------------------------------------------------------------------------------------------


def test_deterministic_zarr_switch(monkeypatch, capsys):
    """with DETERMINISTIC_ZARR, auto writes every zarr result with the CPU writer (one line);
    LZW tiff results (the CPU writer's bytes either way) still follow the rule; on still writes
    zarr results from GPU memory"""
    monkeypatch.setattr(R, "DETERMINISTIC_ZARR", True)
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "auto")
    monkeypatch.setattr(gio, "_cc", lambda: 80)
    R.rule("cppzarr").note_cpu(TILE, 0.585, 4)
    for left in (8, 7):
        assert not gio.plan_write("cppzarr", TILE, 4, left)
    out = capsys.readouterr().out
    assert out.count("GPU I/O:") == 1 and "same from run to run" in out
    R.rule("cpptiff").note_cpu(TILE, 1.82, 4)
    assert gio.plan_write("cpptiff", TILE, 4, 8)  # (the trial)
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "on")
    assert gio.plan_write("cppzarr", TILE, 4, 8)
    assert "deterministic_zarr" in R.describe(4, 80) and R.describe(4, 80)["deterministic_zarr"]


def test_describe_for_the_self_test():
    d = R.describe(4, 80)
    assert d["cppzarr"]["left_8"].startswith("GPU") and d["cppzarr"]["left_1"].startswith("CPU")
    assert d["cpptiff"]["prior_gpu_rate"] is None
    assert d["cpptiff"]["left_8"].startswith("CPU")
    assert d["cpptiff"]["read_guard_bound_s"] is None and d["cppzarr"]["read_guard_bound_s"] > 0
    assert d["cppzarr"]["first_setup_share"] == R.FIRST_SETUP["cppzarr"]
    d = R.describe(16, None)
    assert d["cppzarr"]["left_8"].startswith("CPU")


# ---------------------------------------------------------------------------------------------
# decon_file and a block task with stand-in writers and a fake clock
# ---------------------------------------------------------------------------------------------


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def perf_counter(self):
        return self.t

    def advance(self, s):
        self.t += s


def _clocked(monkeypatch, cpu_s, gpu_s):
    """the writers with costs on a fake clock: the CPU writer ``cpu_s`` seconds a MB of result,
    the GPU write ``gpu_s`` (the GPU writers write the host copy with the CPU writers); the
    decon on the CPU, its result handed over as a DeviceResult inside the sink; the reads on the
    CPU"""
    from petakit5d.decon import rl_gpu
    from petakit5d.tools import mip

    clock = _Clock()
    fake_time = types.SimpleNamespace(perf_counter=clock.perf_counter)
    for mod in (gio, F, B):
        monkeypatch.setattr(mod, "time", fake_time)
    log: list[str] = []
    real_zarr, real_tiff = io.write_zarr, io.write_tiff

    def result(path):
        """a result's write (decon_file's tiles, a block task's array), not a PSF's or a MIP's"""
        base = os.path.basename(os.fspath(path).rstrip("/"))
        return (base.startswith("tile_") and "_MIP_" not in base) or base == "res.zarr"

    def cpu_zarr(data, path, *a, **kw):
        out = real_zarr(data, path, *a, **kw)
        if result(path):
            log.append("cpu")
            clock.advance(cpu_s * data.nbytes / 1e6)
        return out

    def cpu_tiff(data, path, *a, **kw):
        out = real_tiff(data, path, *a, **kw)
        if result(path):
            log.append("cpu")
            clock.advance(cpu_s * data.nbytes / 1e6)
        return out

    def gpu_zarr(result, path, block_size, threads):
        real_zarr(result.array.a, path, block_size=block_size, num_threads=threads)
        log.append("gpu")
        clock.advance(gpu_s * result.nbytes / 1e6)

    def gpu_tiff(result, path, threads):
        real_tiff(result.array.a, path, num_threads=threads)
        log.append("gpu")
        clock.advance(gpu_s * result.nbytes / 1e6)

    def gpu_region(result, path, box, *, stream, num_threads):
        real_zarr(result.array.a, path, bbox=box, create=False, num_threads=num_threads)
        log.append("gpu")
        clock.advance(gpu_s * result.nbytes / 1e6)

    real_call = F._decon_call

    def decon_call(*a, **kw):
        r = list(real_call(*a, **kw))
        d = r[0]
        if isinstance(d, np.ndarray) and d.ndim == 3 and gio.sink_takes(H.FakeArray(d)):
            r[0] = gio.DeviceResult(H.FakeArray(np.ascontiguousarray(d)))
        return tuple(r)

    monkeypatch.setattr(io, "write_zarr", cpu_zarr)
    monkeypatch.setattr(io, "write_tiff", cpu_tiff)
    monkeypatch.setattr(gzarr, "write_result", gpu_zarr)
    monkeypatch.setattr(gtiff, "write_result", gpu_tiff)
    monkeypatch.setattr(gzarr, "write_region", gpu_region)
    monkeypatch.setattr(gzarr, "write_usable", lambda: (True, "", False))
    monkeypatch.setattr(gtiff, "write_usable", lambda c="lzw": (True, "", False))
    monkeypatch.setattr(F, "_decon_call", decon_call)
    monkeypatch.setattr(F, "_gpu_tile", lambda path, threads: None)
    monkeypatch.setattr(rl_gpu, "_to_host", lambda a: a.get())
    monkeypatch.setattr(gio, "axis_max", lambda a, axis: mip.axis_max(a.a, axis))
    monkeypatch.setattr(gio, "_cc", lambda: None)  # (a GPU without a prior)
    H.hide_gpu(monkeypatch)
    monkeypatch.setenv("PETAKIT5D_GPU_IO_MIN_BYTES", "0")
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "auto")
    return log


def _decon_file_gpu(monkeypatch, fns, out, root, **kw):
    real = F.rl_decon_file

    def gpu_call(*args, **k):
        return real(*args, **{**k, "use_gpu": None})

    monkeypatch.setattr(F, "rl_decon_file", gpu_call)
    monkeypatch.setattr(FR, "gpu_free_bytes", lambda: 10**15)
    try:
        H.decon_file(fns, out, root, gpu_job=True, **kw)
    finally:
        monkeypatch.setattr(F, "rl_decon_file", real)


@pytest.mark.parametrize("zarr", [True, False], ids=["zarr", "tiff"])
@pytest.mark.parametrize(
    ("gpu_s", "want"),
    [(3.0, ["cpu", "gpu", "gpu", "gpu"]), (20.0, ["cpu", "gpu", "cpu", "cpu"])],
    ids=["fast GPU write", "slow GPU write"],
)
def test_decon_file_of_four_files(tmp_path, monkeypatch, capsys, zarr, gpu_s, want):
    """a GPU without a prior: the first result by the CPU writer (timed), the second a trial from
    GPU memory (timed), then the faster way; the CPU's files either way, one line per change"""
    fns = H.make(tmp_path, 4)
    ext = {"save_zarr": zarr}
    H.decon_file(fns, str(tmp_path / "cpu"), str(tmp_path), **ext)
    log = _clocked(monkeypatch, 10.0, gpu_s)  # (a tile: 69 kB, 0.69 s by the CPU writer)
    capsys.readouterr()
    _decon_file_gpu(monkeypatch, fns, str(tmp_path / "gpu"), str(tmp_path), **ext)
    assert log == want
    out = capsys.readouterr().out
    changes = 1 + sum(a != b for a, b in zip(want, want[1:], strict=False))
    assert out.count("GPU I/O:") == changes, out
    H.compare_trees(str(tmp_path / "cpu"), str(tmp_path / "gpu"), zarr_bytes=True)


def test_decon_file_with_an_existing_prior_starts_on_the_gpu(tmp_path, monkeypatch):
    """an A100-like prior at 4 threads, 4 files: from GPU memory from the first file"""
    fns = H.make(tmp_path, 4)
    log = _clocked(monkeypatch, 10.0, 0.0)  # (no GPU write timed: the prior throughout)
    monkeypatch.setattr(gio, "_cc", lambda: 80)
    monkeypatch.setattr(F, "_threads", lambda: 4)
    monkeypatch.setattr(R, "PRIOR_ONCE", {"cppzarr": 0.0, "cpptiff": 0.0})
    _decon_file_gpu(monkeypatch, fns, str(tmp_path / "gpu"), str(tmp_path), save_zarr=True)
    assert log == ["gpu"] * 4


def _cpu_timings(monkeypatch):
    """the CPU writes timed for the rule (bytes), every result written by the CPU writer"""
    got = []
    real = gio.note_cpu_write
    monkeypatch.setattr(gio, "plan_write", lambda *a, **k: False)

    def spy(lib, data, seconds, threads):
        got.append(int(data.nbytes))
        real(lib, data, seconds, threads)

    monkeypatch.setattr(gio, "note_cpu_write", spy)
    return got


def test_results_never_deconvolved_are_not_timed(tmp_path, monkeypatch):
    """an all-zero tile skips the decon and writes much faster than data: not a timing"""
    zero = lambda k: np.zeros(H.IM, np.uint16) if k == 2 else H.frame(k)  # noqa: E731
    fns = H.make(tmp_path, 3, zero)
    _clocked(monkeypatch, 10.0, 3.0)
    got = _cpu_timings(monkeypatch)
    _decon_file_gpu(monkeypatch, fns, str(tmp_path / "gpu"), str(tmp_path), save_zarr=True)
    assert len(got) == 2 and len(R.rule("cppzarr").cpu[F._threads()]) == 2


@pytest.mark.parametrize("loop", ["sequential", "overlapped"])
def test_block_task_cpu_then_trial_then_gpu(tmp_path, monkeypatch, capsys, loop):
    """a block task: the first batch by the CPU writer, then a trial from GPU memory, the rest
    from GPU memory, never back; two printed lines; the CPU task's result. The overlapped loop
    (reader and writer threads) plans a batch before the batch before it is written and timed,
    so the trial can come one batch later there"""
    from petakit5d.decon.large import border_psf, border_size, in_place_batches

    shape = (48, 96, 80)
    os.makedirs(tmp_path / "data")
    fn = str(tmp_path / "data" / "big.zarr")
    io.write_zarr(H.frame(3, shape), fn, block_size=(16, 32, 32))
    os.makedirs(tmp_path / "psf")
    H.write_tiff(str(tmp_path / "psf" / "psf.tif"), H.psf())
    psf = str(tmp_path / "psf" / "psf.tif")

    def run(name, use_gpu):
        out = tmp_path / name
        os.makedirs(out / "flags", exist_ok=True)
        p = border_psf(psf, str(out), psf_gen=True, deskew=False, skew_angle=-32.45,
                       dz_psf=H.DZ, dz=H.DZ, threads=2)  # fmt: skip
        ib, ob = in_place_batches(shape, (32, 64, 64), (16, 32, 32), border_size(p.shape, 0))
        res = str(out / "res.zarr")
        io.create_zarr(res, data_size=shape, block_size=(16, 32, 32), dtype="uint16")
        n = ib.shape[0]
        done = B.decon_zarr_block(
            list(range(n)), fn, psf, res, str(out / "flags" / f"b_{n}.mat"), ib.tolist(),
            ob.tolist(), H.XY, H.DZ, background=H.BG, dz_psf=H.DZ, decon_iter=2,
            rl_method="omw", edge_erosion=0, use_gpu=use_gpu,
        )  # fmt: skip
        assert all(done)
        return res, n

    res0, n = run("cpu", False)
    assert n >= 4
    log = _clocked(monkeypatch, 10.0, 3.0)

    # (the batches' decon on the CPU, its result a DeviceResult inside the sink: _clocked)
    def init(self, use_gpu, method, decon_iter, uint16):
        self.reads, self.writes, self.dev, self.stream, self.refuse = (
            False,
            uint16,
            None,
            None,
            None,
        )

    monkeypatch.setattr(B._GPUIO, "__init__", init)
    if loop == "sequential":
        monkeypatch.setattr(B, "_overlap_threads", lambda use_gpu: None)
    else:
        monkeypatch.setattr(B, "_overlap_threads", lambda use_gpu: (1, 1))
    monkeypatch.setattr(gio, "block_mips", lambda a, box, mbs, stream=None: None)
    del log[:]
    capsys.readouterr()
    res1, _ = run("gpu", True)
    if loop == "sequential":
        assert log == ["cpu", "gpu"] + ["gpu"] * (n - 2), log
    else:
        k = log.index("gpu")
        assert 1 <= k <= 2 and log[:k] == ["cpu"] * k and log[k:] == ["gpu"] * (n - k), log
    assert capsys.readouterr().out.count("GPU I/O:") == 2
    H.compare_trees(res0, res1, zarr_bytes=True)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_block_task_length_decides_by_prior_or_rule(tmp_path, monkeypatch, capsys, k):
    """on an A100 (8.0), a task of 3 batches writes every batch from GPU memory untimed; tasks of
    1 and 2 batches follow the rule (no GPU write timed yet, no trial with so few left: the CPU
    writer); the CPU task's result either way"""
    from petakit5d.decon.large import border_psf, border_size, in_place_batches

    shape = (48, 96, 80)
    os.makedirs(tmp_path / "data")
    fn = str(tmp_path / "data" / "big.zarr")
    io.write_zarr(H.frame(3, shape), fn, block_size=(16, 32, 32))
    os.makedirs(tmp_path / "psf")
    H.write_tiff(str(tmp_path / "psf" / "psf.tif"), H.psf())
    psf = str(tmp_path / "psf" / "psf.tif")

    def run(name, use_gpu):
        out = tmp_path / name
        os.makedirs(out / "flags", exist_ok=True)
        p = border_psf(psf, str(out), psf_gen=True, deskew=False, skew_angle=-32.45,
                       dz_psf=H.DZ, dz=H.DZ, threads=2)  # fmt: skip
        ib, ob = in_place_batches(shape, (32, 64, 64), (16, 32, 32), border_size(p.shape, 0))
        res = str(out / "res.zarr")
        io.create_zarr(res, data_size=shape, block_size=(16, 32, 32), dtype="uint16")
        done = B.decon_zarr_block(
            list(range(k)), fn, psf, res, str(out / "flags" / f"b_{k}.mat"), ib.tolist(),
            ob.tolist(), H.XY, H.DZ, background=H.BG, dz_psf=H.DZ, decon_iter=2,
            rl_method="omw", edge_erosion=0, use_gpu=use_gpu,
        )  # fmt: skip
        assert all(done)
        return res

    res0 = run("cpu", False)
    # (a CPU writer far too fast for a few small batches to repay the GPU write's one-time cost:
    # the rule's choice is the CPU writer whether or not the writer thread has timed a batch before
    # the main thread plans the next)
    log = _clocked(monkeypatch, 0.01, 3.0)
    monkeypatch.setattr(gio, "_cc", lambda: 80)

    def init(self, use_gpu, method, decon_iter, uint16):
        self.reads, self.writes, self.refuse = False, uint16, None
        self.dev = self.stream = None

    monkeypatch.setattr(B._GPUIO, "__init__", init)
    monkeypatch.setattr(gio, "block_mips", lambda a, box, mbs, stream=None: None)
    del log[:]
    capsys.readouterr()
    res1 = run("gpu", True)
    out = capsys.readouterr().out
    r = R.rule("cppzarr")
    if k >= 3:
        assert log == ["gpu"] * k and "a block task of 3 batches" in out
        assert r.first is None and r.gpu == []  # (untimed)
    else:
        assert log == ["cpu"] * k and "a block task of" not in out
    H.compare_trees(res0, res1, zarr_bytes=True)


@pytest.mark.parametrize("loop", ["sequential", "overlapped"])
def test_empty_batches_are_not_timed(tmp_path, monkeypatch, loop):
    """a block task's batches outside the masks write zeros, much faster than data: not timings
    (the batches in the masks are)"""
    from petakit5d.decon import large as L
    from petakit5d.decon.large import border_psf, border_size, in_place_batches

    shape = (48, 96, 80)
    os.makedirs(tmp_path / "data")
    fn = str(tmp_path / "data" / "big.zarr")
    io.write_zarr(H.frame(3, shape), fn, block_size=(16, 32, 32))
    os.makedirs(tmp_path / "psf")
    H.write_tiff(str(tmp_path / "psf" / "psf.tif"), H.psf())
    psf = str(tmp_path / "psf" / "psf.tif")
    out = tmp_path / "gpu"
    os.makedirs(out / "flags")
    p = border_psf(psf, str(out), psf_gen=True, deskew=False, skew_angle=-32.45, dz_psf=H.DZ,
                   dz=H.DZ, threads=2)  # fmt: skip
    ib, ob = in_place_batches(shape, (32, 64, 64), (16, 32, 32), border_size(p.shape, 0))
    res = str(out / "res.zarr")
    io.create_zarr(res, data_size=shape, block_size=(16, 32, 32), dtype="uint16")
    _clocked(monkeypatch, 10.0, 3.0)
    got = _cpu_timings(monkeypatch)

    def init(self, use_gpu, method, decon_iter, uint16):
        self.reads, self.writes, self.refuse = False, uint16, None
        self.dev = self.stream = None

    monkeypatch.setattr(B._GPUIO, "__init__", init)
    monkeypatch.setattr(B, "_overlap_threads", lambda u: None if loop == "sequential" else (1, 1))
    monkeypatch.setattr(L, "_use_masks", lambda m: ["(stand-in)"])
    # (the batches whose x starts at 0 are outside the masks)
    monkeypatch.setattr(L, "masks_empty", lambda masks, box, num_threads=None: box[2] == 0)
    n = ib.shape[0]
    full = [int(np.prod([b[q + 3] - b[q] for q in range(3)])) * 2 for b in ob if b[2] != 0]
    assert 0 < len(full) < n
    done = B.decon_zarr_block(
        list(range(n)), fn, psf, res, str(out / "flags" / f"b_{n}.mat"), ib.tolist(),
        ob.tolist(), H.XY, H.DZ, background=H.BG, dz_psf=H.DZ, decon_iter=2, rl_method="omw",
        edge_erosion=0, use_gpu=True, mask_fullpaths=["(stand-in)"],
    )  # fmt: skip
    assert all(done)
    assert sorted(got) == sorted(full), (got, full)


# ---------------------------------------------------------------------------------------------
# on a GPU
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def gpu(monkeypatch):
    return H.gpu_setup(monkeypatch, H.zarr_usable)


def _gpu_writes(monkeypatch):
    n = {"zarr": 0, "tiff": 0}
    rz, rt = gzarr.write_result, gtiff.write_result

    def z(*a, **kw):
        rz(*a, **kw)
        n["zarr"] += 1

    def t(*a, **kw):
        rt(*a, **kw)
        n["tiff"] += 1

    monkeypatch.setattr(gzarr, "write_result", z)
    monkeypatch.setattr(gtiff, "write_result", t)
    return n


def _trees_equal(a, b, zarr):
    """off's results: tiff (and MIP) files byte for byte; zarr arrays by metadata and voxels
    (their chunks are the GPU compressor's where written from GPU memory)"""
    return H.compare_trees(a, b, zarr_bytes=False) if zarr else H.compare_trees(a, b)


@pytest.mark.gpu
@pytest.mark.parametrize("zarr", [True, False], ids=["zarr", "tiff"])
def test_auto_gives_offs_results_whatever_mix_it_writes(gpu, tmp_path, monkeypatch, zarr):
    """auto with a scripted rule (CPU, GPU, CPU, GPU) and with the real one: off's voxels and
    metadata (tiff bytes) whatever mix of writers it used; the GPU writes counted"""
    from petakit5d.decon import rl

    shape = (40, 96, 88)
    fns = H.make(tmp_path, 4, lambda k: H.frame(k, shape))
    kw = {"save_zarr": zarr, "mip_axis": (1, 1, 1)}
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "off")
    H.decon_file(fns, str(tmp_path / "off"), str(tmp_path), gpu_job=True, **kw)
    n = _gpu_writes(monkeypatch)
    lib = "zarr" if zarr else "tiff"
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "auto")
    script = iter([False, True, False, True])
    real_plan = R.WriteRule.plan

    def scripted(self, *a, **k):
        p = real_plan(self, *a, **k)
        p.gpu = next(script)
        return p

    monkeypatch.setattr(R.WriteRule, "plan", scripted)
    rl.clear_otf_cache()
    H.decon_file(fns, str(tmp_path / "mix"), str(tmp_path), gpu_job=True, **kw)
    assert n[lib] == 2, n
    _trees_equal(str(tmp_path / "off"), str(tmp_path / "mix"), zarr)
    # (the CPU writes and the GPU writes were timed for the rule)
    r = R.rule("cppzarr" if zarr else "cpptiff")
    assert r.first is not None and sum(len(v) for v in r.cpu.values()) == 2
    monkeypatch.setattr(R.WriteRule, "plan", real_plan)
    monkeypatch.setattr(R, "_rules", {})
    rl.clear_otf_cache()
    before = n[lib]
    H.decon_file(fns, str(tmp_path / "rule"), str(tmp_path), gpu_job=True, **kw)
    assert 0 <= n[lib] - before <= 4
    _trees_equal(str(tmp_path / "off"), str(tmp_path / "rule"), zarr)


@pytest.mark.gpu
@pytest.mark.parametrize("zarr", [True, False], ids=["zarr", "tiff"])
def test_on_writes_every_result_from_gpu_memory(gpu, tmp_path, monkeypatch, zarr):
    """on is dev's former auto: every result the rules take from GPU memory, no rule"""
    from petakit5d.decon import rl

    fns = H.make(tmp_path, 3, lambda k: H.frame(k, (40, 96, 88)))
    kw = {"save_zarr": zarr}
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "off")
    H.decon_file(fns, str(tmp_path / "off"), str(tmp_path), gpu_job=True, **kw)
    n = _gpu_writes(monkeypatch)
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "on")
    rl.clear_otf_cache()
    H.decon_file(fns, str(tmp_path / "on"), str(tmp_path), gpu_job=True, **kw)
    assert n["zarr" if zarr else "tiff"] == 3 and R._rules == {}
    _trees_equal(str(tmp_path / "off"), str(tmp_path / "on"), zarr)


@pytest.mark.gpu
def test_read_guard_sends_reads_to_the_cpu_on_a_gpu(gpu, tmp_path, monkeypatch, capsys):
    """a guard whose bound every read exceeds: two GPU reads, then the CPU's, with one line;
    the results are off's"""
    from petakit5d.decon import rl

    fns = H.make(tmp_path, 4, lambda k: H.frame(k, (40, 96, 88)), ext=".zarr")
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "off")
    H.decon_file(fns, str(tmp_path / "off"), str(tmp_path), gpu_job=True)
    reads = {"n": 0}
    real = gzarr.read_tile

    def spy(*a, **kw):
        t = real(*a, **kw)
        reads["n"] += t is not None
        return t

    monkeypatch.setattr(gzarr, "read_tile", spy)
    monkeypatch.setattr(F, "_gpu_reader", lambda path: spy if path.endswith(".zarr") else None)
    monkeypatch.setattr(R, "GUARD_SLACK", -1e9)
    monkeypatch.setattr(R, "gds_in_use", lambda: True)  # (as on a node reading through GDS)
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "read")
    capsys.readouterr()
    rl.clear_otf_cache()
    H.decon_file(fns, str(tmp_path / "read"), str(tmp_path), gpu_job=True)
    assert reads["n"] == 2 and "GPU reads in a row" in gzarr._off
    assert capsys.readouterr().out.count("GPU reads in a row") == 1
    H.compare_trees(str(tmp_path / "off"), str(tmp_path / "read"), zarr_bytes=True)


@pytest.mark.gpu
def test_a_cuda_error_ends_every_polling_wait_on_a_gpu(gpu, monkeypatch):
    """an event whose query returns a CUDA error (an invalid handle here: no GPU fault is made):
    CuPy's ``done`` is False for it, and every polling wait raises the error in time"""
    from petakit5d.decon import rl_gpu

    cp = gpu
    error = cp.cuda.runtime.CUDARuntimeError
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "auto")
    ev = cp.cuda.Event(block=False, disable_timing=True)
    ev.record()
    ev.synchronize()
    handle = ev.ptr
    assert _in_thread(lambda: gio._wait_done(ev)) is None  # (a healthy event: returns)
    ev.ptr = 0
    try:
        assert cp.cuda.runtime.eventQuery(ev.ptr) not in (0, 600) and not ev.done
        r = gio.DeviceResult(cp.zeros((2, 4, 4), cp.uint16), ev)
        called = []
        waits = {
            "_wait_done": lambda: gio._wait_done(ev),
            "_gpu_write": lambda: gio._gpu_write(
                r, lambda: called.append(1), None, gzarr, "cppzarr"
            ),
            "host": lambda: B._GPUIO(False, "omw", 2, True).host(r),
            "_wait_piece": lambda: rl_gpu._wait_piece(ev),
        }
        for name, wait in waits.items():
            assert isinstance(_in_thread(wait), error), name
        assert called == []
    finally:
        ev.ptr = handle
    assert int(cp.arange(5).sum()) == 10  # (the GPU still works)


@pytest.mark.gpu
def test_selftest_reports_the_rule(gpu, monkeypatch):
    from petakit5d.gpu import selftest

    monkeypatch.setenv("PETAKIT5D_GPU_IO", "auto")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = selftest.run((24, 32, 40))
    b = r["io_rule"]
    assert b["mode"] == "auto" and b["threads"] >= 1 and b["compute_capability"] >= 70
    for lib in ("cppzarr", "cpptiff"):
        assert {"left_1", "left_8", "prior_once_s", "read_guard_bound_s"} <= set(b[lib])
    assert isinstance(b["nvidia_fs_loaded"], bool) and "CPPZARR_GDS" in b
