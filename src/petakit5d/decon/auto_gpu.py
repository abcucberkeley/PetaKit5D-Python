"""``decon_dataset``'s ``gpu_job=None``: the GPU or the CPU for a call outside Slurm mode (parity
row DC11). The GPU is taken if the largest file (or batch) fits in its free memory, if it passes a
short check and no other process keeps it busy, and if the call is large enough that the start of
the GPU pays. One choice for all files of a call: voxels made on the two can differ by 1 count."""

from __future__ import annotations

import contextlib
import math
import time
from collections.abc import Sequence
from typing import Any, NamedTuple

__all__ = ["Choice", "choose", "files_to_make", "gpu_need", "kept_on", "mixed", "say"]

# voxels x (iterations + 1) per CPU from which the GPU is taken (parity row DC11): in a process that
# has not started CUDA, which takes 0.5 to 1.5 s, and in one that has. A CPU core takes 25 to 45 ns
# per voxel and iteration.
START_WORK = 4e7
GPU_WORK = 1e7
# other processes keep a GPU busy that hold more than this part of its memory, or that compute on it
# at this load (%) or more
OTHERS_MEMORY = 0.25
OTHERS_LOAD = 50
# (a load that ends within a second was this process's last call: looks, and s between them)
LOAD_LOOKS, LOAD_PAUSE = 5, 0.25


class Choice(NamedTuple):
    gpu: bool
    why: str  # ('': nothing to compute)
    other: bool = True  # whether the other one could be asked for


def say(choice: Choice) -> None:
    """the call's one line"""
    if choice.why:
        this, other = ("GPU", "CPU") if choice.gpu else ("CPU", "GPU")
        ask = f" (gpu_job={not choice.gpu}: the {other}, whose voxels can differ by 1 count)"
        print(f"The {this} deconvolves: {choice.why}{ask if choice.other else ''}.", flush=True)


def files_to_make(
    paths: Sequence[str],
    decon_paths: Sequence[str],
    fnames: Sequence[str],
    fd_inds: Sequence[int],
    ext: str,
    marker_minutes: float = 0,
) -> tuple[list[int], set[int]]:
    """(the files without a result, the datasets among theirs that have results, or a file that
    another process makes now: its marker is younger than ``marker_minutes``)"""
    import os

    from petakit5d.jobs.files import marker_age_minutes

    missing, begun = [], set()
    for i, name in enumerate(fnames):
        d = fd_inds[i]
        result = f"{decon_paths[d]}/{os.path.splitext(name)[0]}{ext}"
        if os.path.exists(result):
            begun.add(d)
            continue
        if os.path.exists(paths[d] + name):
            missing.append(i)
        if d not in begun:
            with contextlib.suppress(OSError):  # (no marker)
                if marker_age_minutes(f"{result[:-4]}.tmp", marker_minutes) < marker_minutes:
                    begun.add(d)
    return missing, begun & {fd_inds[i] for i in missing}


def _made_on(before: Sequence[dict[str, Any] | None], begun: set[int]) -> dict[Any, list[int]]:
    out: dict[Any, list[int]] = {}
    for d in sorted(begun):
        out.setdefault((before[d] or {}).get("GPUJob"), []).append(d)
    return out


def kept_on(before: Sequence[dict[str, Any] | None], begun: set[int]) -> bool | None:
    """whether the datasets that this call goes on with were begun on the GPU, by the parameters
    recorded beside their results; None: there are none, no record, or both"""
    said = set(_made_on(before, begun))
    return said.pop() if len(said) == 1 and said <= {True, False} else None


def mixed(
    before: Sequence[dict[str, Any] | None], begun: set[int], paths: Sequence[str], gpu: bool
) -> str:
    """the text of the warning that a call goes on with datasets that were begun on the other
    device than the one it takes; ''"""
    other = _made_on(before, begun).get(not gpu, [])
    if not other:
        return ""
    this, that = ("GPU", "CPU") if gpu else ("CPU", "GPU")
    return (
        f"The missing results are made on the {this}, and those that exist are the {that}'s in "
        f"{', '.join(paths[d] for d in other)}: their voxels can differ by 1 count. For results of "
        f"one kind, make the missing ones of these folders in a call with gpu_job={not gpu}."
    )


def _fast(size: Sequence[int]) -> bool:
    """sizes whose FFTs need no larger work area (no prime factor above 7)"""
    for n in size:
        n = int(n)
        for p in (2, 3, 5, 7):
            while n and n % p == 0:
                n //= p
        if n != 1:
            return False
    return True


def gpu_need(
    size: Sequence[int],
    dtype: str,
    *,
    method: str,
    fft_padding: str | None,
    gpu_spectra: str | None,
    edge_fill: str | None,
    border: Sequence[int],
    mask: bool,
    background: Any = None,
    debug: bool = False,
    batches: tuple[Any, Any] | None = None,
) -> int:
    """bytes of GPU memory for a file of ``size`` (z, y, x) and ``dtype`` (its MATLAB class), or for
    the largest of its batches (``batches``: batch size and, in place, block size)"""
    from petakit5d.decon import edges, rl_gpu, spectra
    from petakit5d.decon.large import filled_batches, in_memory_batches, in_place_batches

    fill = edges.resolve(edge_fill)
    reach = None if fill == "none" else edges.border_reach(fill, border)
    size = tuple(int(v) for v in size)
    if batches is None:
        boxes = [(0, 0, 0, *size)]
    else:
        batch, block = batches
        if fill != "none":
            boxes = filled_batches(
                size, batch, block, border, method=method, fft_padding=fft_padding, edge_fill=fill
            )[0]
        elif block is None:
            boxes = in_memory_batches(size, batch, border)[0]
        else:
            boxes = in_place_batches(size, batch, block, border)[0]
    half = spectra.resolve(gpu_spectra, method) == "half" and spectra.takes(
        dtype, background, debug
    )
    kind = {"uint16": "uint16", "double": "float64"}.get(dtype, "float32")
    need = 0
    # (the fill keeps a mask too)
    rule: dict[str, Any] = {"use_mex": half, "mask": mask or reach is not None}
    for full in {
        edges.fft_shape(v, method, fft_padding, reach, e) for v, e in edges._batches(boxes, size)
    }:
        rule["layout"] = spectra.layout_by_size(method, full)
        m = rl_gpu.memory_need(method, full, kind, **rule)
        # (cuFFT's work area is up to twice as large; at an odd length of half spectra's halved axis
        # the need has it as it is, at any size)
        if not _fast(full) and not (half and spectra.halved(method, full) % 2):
            m = rl_gpu.memory_need(method, full, kind, plan_bytes=2 * m.plan, **rule)
        need = max(need, m.total)
    return need + rl_gpu._SLACK


def _others(dev: Any) -> str:
    """how other processes use the GPU, if they keep it busy; ''"""
    from petakit5d.gpu import io as gpu_io
    from petakit5d.gpu import memory as gpu_memory
    from petakit5d.gpu import usage

    used = usage.of_others(dev.pci_bus_id)
    for _ in range(LOAD_LOOKS - 1):
        if used is None or used.load < OTHERS_LOAD:
            break
        time.sleep(LOAD_PAUSE)
        used = usage.of_others(dev.pci_bus_id) or used
    if used is not None and used.memory is not None:
        memory = used.memory
    else:  # (all that is in use, but what this process holds)
        gpu_io.release()
        held = gpu_memory.pool_bytes()["used"]
        memory = dev.total_bytes - gpu_memory.available_bytes() - held
    if memory > OTHERS_MEMORY * dev.total_bytes:
        gib = f"{memory / 2**30:.3g} of its {dev.total_bytes / 2**30:.3g} GiB"
        return f"other processes hold {gib}"
    if used is not None and used.load >= OTHERS_LOAD:
        return f"other processes compute on it ({used.load} % load)"
    return ""


def choose(
    *,
    method: str,
    sizes: Sequence[Sequence[int]],
    iterations: Sequence[float],
    need: Any,
    kept: bool | None = None,
) -> Choice:
    """The GPU or the CPU for the files of ``sizes`` (z, y, x), each with its ``iterations``.
    ``need``: a function that gives the bytes of GPU memory of the largest; ``kept``: ``kept_on``'s
    answer for the results that are there already."""
    from petakit5d.core.threads import available_cpus
    from petakit5d.gpu import device

    if not sizes:
        return Choice(bool(kept), "")
    if method.lower() not in ("omw", "simplified"):
        return Choice(False, f"the method '{method}' runs on the CPU only", False)
    if kept is False:
        return Choice(False, "it made the results that are there already")
    if kept is None:
        cpus = available_cpus()
        voxels = [math.prod(int(v) for v in s) for s in sizes]
        work = sum(v * (n + 1) for v, n in zip(voxels, iterations, strict=True)) / cpus
        if not work >= (GPU_WORK if device.started() else START_WORK):
            n = len(sizes)
            return Choice(
                False,
                f"{n} file{'s' if n > 1 else ''} of {sum(voxels) / 1e6:.3g} million voxels "
                f"{'are' if n > 1 else 'is'} done on {cpus} CPUs before a GPU's start pays",
            )
    count = device.gpu_count()
    if count.usable == 0:
        why = f"no GPU can be used: {count.reason or 'none is found'}"
        return Choice(False, why.rstrip("."), False)
    try:
        dev = device.select_device()
    except device.GPUUnavailableError as e:
        return Choice(False, f"no GPU can be used: {e}".rstrip("."), False)
    name = f"GPU {dev.index} ({dev.name})"
    if kept is None and (busy := _others(dev)):
        return Choice(False, f"{name} is in use: {busy}")
    choice = _fits(name, int(need()))
    if choice.gpu and kept:
        return Choice(True, "it made the results that are there already, and " + choice.why)
    return choice


def _fits(name: str, want: int) -> Choice:
    """whether the GPU that is current has the memory, and works"""
    from petakit5d.gpu import io as gpu_io
    from petakit5d.gpu import selftest
    from petakit5d.gpu.memory import available_bytes

    available = available_bytes()
    if want > available and gpu_io.release():
        available = available_bytes()
    has = f"needs {want / 2**30:.3g} GiB of GPU memory and {available / 2**30:.3g} GiB are free"
    if want > available:
        less = "large_file=True or a smaller batch_size needs less"
        return Choice(False, f"the largest piece {has} on {name}; {less}", False)
    if bad := selftest.quick():
        return Choice(False, f"{name} failed a short check: {bad}", False)
    return Choice(True, f"the largest piece {has} on {name}")
