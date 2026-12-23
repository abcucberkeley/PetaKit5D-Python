"""The block task's batch loop (petakit5d.decon.block): the overlapped loop, which reads the next
batch and writes the one before while a batch is deconvolved (a GPU task's), against the
sequential loop (a CPU task's, and MATLAB's RLdecon_for_zarr_block).

The overlapped loop runs on the CPU here with ``_overlap_threads`` forced: its outputs equal the
sequential loop's bit for bit (batch layouts with odd remainders, uint16 and single data, batches
outside the masks, an all-zero batch, a result on the read buffer, MIPs in the flag, a task-made
PSF); a failed read, decon or write fails the task as the sequential loop does, with the same
batches written, no flag and no I/O thread left; a task rerun after a failure, and the second
task of a call whose first task is done, give the result of an uninterrupted run; at most one
batch is read ahead and one written behind; the I/O threads split the task's CPUs. With a GPU,
the GPU task's overlapped loop against its sequential loop.
"""

from __future__ import annotations

import os
import threading
import time
import warnings

import numpy as np
import pytest

from petakit5d.decon import block as B
from petakit5d.decon import large as L
from petakit5d.testing.synth import CounterRNG, beads, decon_psf, write_tiff, write_zarr

XY, DZ, BG = 0.108, 0.2, 100
SHAPE = (29, 45, 39)  # (z, y, x): odd sizes, not multiples of the batches
BORDER = 4
# (y0, y1, x0, x1) where the input is zero: the "yx" batch at y 16, x 16 (with its border) has no
# data (RLdecon only crops it)
ZERO = (12, 36, 12, 36)

# (z, y, x) batch sizes: 3 x 3 x 1, 1 x 1 x 3 and 2 x 3 x 3 batches with odd remainders
LAYOUTS = {"yx": (29, 16, 16), "z": (10, 45, 39), "zyx": (16, 20, 16)}
# zeros of the xy mask: of the "yx" batches, the fifth (y 16, x 0) and the last (y 32, x 32)
MASKED = [(16, 32, 0, 16), (32, 45, 32, 39)]


def _volume(dtype) -> np.ndarray:
    rng = CounterRNG(7, "block_overlap")
    nz, ny, nx = SHAPE
    u = rng.uniform((12, 3))
    pos = np.column_stack([2 + (nz - 4) * u[:, 0], 3 + (ny - 6) * u[:, 1], 3 + (nx - 6) * u[:, 2]])
    im = beads(SHAPE, pos, (1.2, 1.0), 1000.0, float(BG))
    im[:, ZERO[0] : ZERO[1], ZERO[2] : ZERO[3]] = 0
    if dtype == np.uint16:
        return np.floor(im + np.float32(0.5)).astype(np.uint16)
    return im.astype(np.float32)


def _boxes(batch) -> tuple[list[list[int]], list[list[int]]]:
    """(input boxes with the border, regions) of the batches, z fastest; a batch without data
    first"""
    regions = []
    for y0 in range(0, SHAPE[1], batch[1]):
        for x0 in range(0, SHAPE[2], batch[2]):
            for z0 in range(0, SHAPE[0], batch[0]):
                r = [z0, y0, x0]
                regions.append(r + [min(r[q] + batch[q], SHAPE[q]) for q in range(3)])

    def in_box(r):
        return [max(r[q] - BORDER, 0) for q in range(3)] + [
            min(r[q + 3] + BORDER, SHAPE[q]) for q in range(3)
        ]

    def no_data(r):
        b = in_box(r)
        return ZERO[0] <= b[1] and b[4] <= ZERO[1] and ZERO[2] <= b[2] and b[5] <= ZERO[3]

    zero = [r for r in regions if no_data(r)]
    regions = zero + [r for r in regions if r not in zero]
    return [in_box(r) for r in regions], regions


def _setup(folder, dtype=np.uint16, mask_zeros=None) -> dict:
    """the input zarr, the PSF, the result zarr (of the input's class) and the flag folder; with
    ``mask_zeros`` ((y0, y1, x0, x1) rectangles) 2D masks that are zero there"""
    from petakit5d.io import create_zarr

    os.makedirs(folder)
    fn = os.path.join(folder, "in.zarr")
    write_zarr(fn, _volume(dtype), (8, 16, 16))
    psf = os.path.join(folder, "PSF.tif")
    write_tiff(
        psf, np.floor(decon_psf((15, 15, 15), (1.5, 1.2)) + np.float32(0.5)).astype(np.uint16)
    )
    out = os.path.join(folder, "out.zarr")
    cls = "uint16" if dtype == np.uint16 else "single"
    create_zarr(out, data_size=SHAPE, block_size=(8, 16, 16), dtype=cls)
    os.makedirs(os.path.join(folder, "flags"))
    s = {"fn": fn, "psf": psf, "out": out, "flag": os.path.join(folder, "flags", "blocks_1_1.mat")}
    if mask_zeros is not None:
        nz, ny, nx = SHAPE
        xy = np.ones((1, ny, nx), np.uint8)
        for y0, y1, x0, x1 in mask_zeros:
            xy[:, y0:y1, x0:x1] = 0
        masks = []
        for name, m in (
            ("xy", xy),
            ("xz", np.ones((1, nx, nz), np.uint8)),
            ("yz", np.ones((1, ny, nz), np.uint8)),
        ):
            p = os.path.join(folder, f"mask_{name}.zarr")
            write_zarr(p, m, (1, 32, 32), "matlab")
            masks.append(p)
        s["masks"] = masks
    return s


def _run(s, layout="yx", *, overlap=None, monkeypatch=None, inds=None, flag=None, **kw):
    """decon_zarr_block on the setup's batches (all of them, or ``inds``): the sequential loop,
    or the overlapped one with ``overlap`` = (reader, writer) threads"""
    inputs, regions = _boxes(LAYOUTS[layout])
    inds = list(range(len(regions))) if inds is None else list(inds)
    monkeypatch.setattr(B, "_overlap_threads", lambda use_gpu: overlap)
    opts = {
        "background": BG,
        "decon_iter": 2,
        "rl_method": "simplified",
        "psf_gen": False,
        "dz_psf": DZ,
        "use_gpu": False,
        "save_16bit": True,
    }
    if "masks" in s:
        opts["mask_fullpaths"] = s["masks"]
    opts.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return B.decon_zarr_block(
            inds,
            s["fn"],
            s["psf"],
            s["out"],
            flag or s["flag"],
            [inputs[i] for i in inds],
            [regions[i] for i in inds],
            XY,
            DZ,
            **opts,
        )


def _read(p) -> np.ndarray:
    from petakit5d.io import read_zarr

    return read_zarr(p)


def same_bits(a, b) -> None:
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape, (a.dtype, a.shape, b.dtype, b.shape)
    assert np.array_equal(
        np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8)
    )


def _no_io_threads() -> None:
    left = [t.name for t in threading.enumerate() if t.name.startswith("pk5d-decon-")]
    assert not left, f"I/O threads are still running: {left}"


def _flag_mips(flag):
    from petakit5d.io import read_mat

    v = read_mat(flag)
    return {k: v[k] for k in ("blockBboxes", "mipBatchSize", "xMIPs", "yMIPs", "zMIPs")}


# ---------------------------------------------------------------------------------------------
# the overlapped loop's outputs are the sequential loop's
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("layout", sorted(LAYOUTS))
@pytest.mark.parametrize("dtype", [np.uint16, np.float32], ids=["uint16", "single"])
def test_overlapped_loop_writes_the_sequential_result(tmp_path, monkeypatch, layout, dtype):
    kw = {"save_16bit": dtype == np.uint16}
    seq = _setup(str(tmp_path / "seq"), dtype)
    ovl = _setup(str(tmp_path / "ovl"), dtype)
    done_seq = _run(seq, layout, monkeypatch=monkeypatch, **kw)
    done_ovl = _run(ovl, layout, overlap=(2, 1), monkeypatch=monkeypatch, **kw)
    assert done_ovl == done_seq and all(done_seq)
    a = _read(ovl["out"])
    same_bits(a, _read(seq["out"]))
    assert a.dtype == (np.uint16 if dtype == np.uint16 else np.float32)
    assert np.any(a), "nothing was deconvolved"
    assert os.path.isfile(ovl["flag"]) and os.path.isfile(seq["flag"])
    _no_io_threads()


def test_overlapped_loop_keeps_masked_batches_mips_and_the_task_psf(tmp_path, monkeypatch):
    # batches outside the masks in the middle and at the end (one read ahead finds them empty),
    # the MIPs of the blocks in the flag, and the PSF a lone task makes (RLdecon's task_psf)
    kw = {"mip_batch_size": (16, 16, 16), "psf_gen": True}
    seq = _setup(str(tmp_path / "seq"), mask_zeros=MASKED)
    ovl = _setup(str(tmp_path / "ovl"), mask_zeros=MASKED)
    calls = []
    real = L._rl_batch

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(L, "_rl_batch", spy)
    assert all(_run(seq, "yx", monkeypatch=monkeypatch, **kw))
    n_seq = len(calls)
    assert all(_run(ovl, "yx", overlap=(1, 1), monkeypatch=monkeypatch, **kw))
    assert len(calls) - n_seq == n_seq == 7  # of 9 batches
    out = _read(ovl["out"])
    same_bits(out, _read(seq["out"]))
    assert not np.any(out[:, 16:32, :16]) and not np.any(out[:, 32:, 32:])
    assert np.any(out)
    m_seq, m_ovl = _flag_mips(seq["flag"]), _flag_mips(ovl["flag"])
    for k in m_seq:
        a, b = np.asarray(m_seq[k], dtype=object), np.asarray(m_ovl[k], dtype=object)
        assert a.shape == b.shape, k
        for x, y in zip(a.reshape(-1), b.reshape(-1), strict=True):
            same_bits(x, y)
    made = sorted(os.listdir(os.path.join(str(tmp_path / "seq"), "psfgen")))
    assert made and made == sorted(os.listdir(os.path.join(str(tmp_path / "ovl"), "psfgen")))
    for name in made:
        p = os.path.join("psfgen", name)
        with open(os.path.join(str(tmp_path / "seq"), p), "rb") as f1:
            with open(os.path.join(str(tmp_path / "ovl"), p), "rb") as f2:
                assert f1.read() == f2.read(), name


def test_a_result_on_the_read_buffer_is_written_from_a_copy(tmp_path, monkeypatch):
    # a decon whose result is a view of its batch (none of today's: a crop is a copy): a slow
    # write of it must not see the batch after next, which the reader puts in that buffer
    from petakit5d import io

    def view(rawdata, out_fn, psf_fn, xy, dz, dz_psf, box, kw):
        return rawdata[box[0] : box[3]]  # (the batches of layout "z" have the whole y and x)

    monkeypatch.setattr(L, "_rl_batch", view)
    seq = _setup(str(tmp_path / "seq"))
    ovl = _setup(str(tmp_path / "ovl"))
    _run(seq, "z", monkeypatch=monkeypatch)
    real = io.write_zarr

    def slow(*a, **k):
        time.sleep(0.3)
        return real(*a, **k)

    monkeypatch.setattr(io, "write_zarr", slow)
    _run(ovl, "z", overlap=(1, 1), monkeypatch=monkeypatch)
    same_bits(_read(ovl["out"]), _read(seq["out"]))
    same_bits(_read(seq["out"]), _read(seq["fn"]))


# ---------------------------------------------------------------------------------------------
# failures: the task fails as the sequential loop fails, nothing more is written, no flag
# ---------------------------------------------------------------------------------------------


class Boom(RuntimeError):
    pass


def _fail_read(monkeypatch, at):
    """read_zarr fails on the input box of batch ``at``"""
    from petakit5d import io

    inputs, _ = _boxes(LAYOUTS["yx"])
    real = io.read_zarr

    def f(path, *a, **k):
        if path.endswith("in.zarr") and list(k.get("input_bbox") or []) == inputs[at]:
            raise Boom("read")
        return real(path, *a, **k)

    monkeypatch.setattr(io, "read_zarr", f)


def _fail_decon(monkeypatch, at):
    n = []
    real = L._rl_batch

    def f(*a, **k):
        n.append(1)
        if len(n) == at + 1:
            raise Boom("decon")
        return real(*a, **k)

    monkeypatch.setattr(L, "_rl_batch", f)


def _fail_write(monkeypatch, at):
    from petakit5d import io

    _, regions = _boxes(LAYOUTS["yx"])
    real = io.write_zarr

    def f(data, path, *a, **k):
        if list(k.get("bbox") or []) == regions[at]:
            # half a batch is written, then the write fails
            r = regions[at]
            half = [r[0], r[1], r[2], r[3], r[1] + (r[4] - r[1]) // 2, r[5]]
            real(data[:, : half[4] - r[1]], path, *a, **{**k, "bbox": half})
            raise Boom("write")
        return real(data, path, *a, **k)

    monkeypatch.setattr(io, "write_zarr", f)


@pytest.mark.parametrize("where", ["read", "decon", "write"])
@pytest.mark.parametrize("at", [0, 4, 8])
def test_a_failure_fails_the_task_as_the_sequential_loop(tmp_path, monkeypatch, where, at):
    fail = {"read": _fail_read, "decon": _fail_decon, "write": _fail_write}[where]
    outs = {}
    for name, overlap in (("seq", None), ("ovl", (1, 1))):
        s = _setup(str(tmp_path / name))
        with monkeypatch.context() as m:
            fail(m, at)
            with pytest.raises(Boom, match=where):
                _run(s, "yx", overlap=overlap, monkeypatch=m)
        assert not os.listdir(os.path.dirname(s["flag"])), "a flag was written"
        _no_io_threads()
        outs[name] = _read(s["out"])
    # the same batches were written (the batches before the failure, and half the failed write)
    same_bits(outs["ovl"], outs["seq"])


def test_a_failed_write_behind_is_attached_to_the_next_decons_error(tmp_path, monkeypatch):
    # the write of batch 3 (0-based) fails while batch 4 is deconvolved, and that decon fails
    # too: the task fails with the decon's error, the write's attached (a note and its context);
    # the sequential loop stops at the write
    from petakit5d import io

    _, regions = _boxes(LAYOUTS["yx"])
    real_w, real_d = io.write_zarr, L._rl_batch
    n = []

    def w(data, path, *a, **k):
        if list(k.get("bbox") or []) == regions[3]:
            raise Boom("write 3")
        return real_w(data, path, *a, **k)

    def d(*a, **k):
        n.append(1)
        if len(n) == 5:
            raise Boom("decon 4")
        return real_d(*a, **k)

    for name, overlap in (("seq", None), ("ovl", (1, 1))):
        s = _setup(str(tmp_path / name))
        n.clear()
        with monkeypatch.context() as m:
            m.setattr(io, "write_zarr", w)
            m.setattr(L, "_rl_batch", d)
            with pytest.raises(Boom) as e:
                _run(s, "yx", overlap=overlap, monkeypatch=m)
        _no_io_threads()
        if overlap is None:
            assert str(e.value) == "write 3" and not getattr(e.value, "__notes__", None)
            continue
        assert str(e.value) == "decon 4"
        assert isinstance(e.value.__context__, Boom) and str(e.value.__context__) == "write 3"
        notes = getattr(e.value, "__notes__", [])
        assert len(notes) == 1 and "batch 4" in notes[0] and "write 3" in notes[0], notes


def test_a_failed_read_ahead_waits_for_the_write_behind(tmp_path, monkeypatch):
    # the batch before the failed read is written, even when its write is slower than the read
    from petakit5d import io

    s = _setup(str(tmp_path / "ovl"))
    ref = _setup(str(tmp_path / "ref"))
    with monkeypatch.context() as m:
        _fail_read(m, 3)
        with pytest.raises(Boom):
            _run(ref, "yx", monkeypatch=m)
    real = io.write_zarr

    def slow(*a, **k):
        time.sleep(0.3)
        return real(*a, **k)

    with monkeypatch.context() as m:
        _fail_read(m, 3)
        m.setattr(io, "write_zarr", slow)
        with pytest.raises(Boom):
            _run(s, "yx", overlap=(1, 1), monkeypatch=m)
    _no_io_threads()
    same_bits(_read(s["out"]), _read(ref["out"]))


# ---------------------------------------------------------------------------------------------
# resumed tasks
# ---------------------------------------------------------------------------------------------


def test_a_task_rerun_after_a_failure_gives_the_uninterrupted_result(tmp_path, monkeypatch):
    ref = _setup(str(tmp_path / "ref"))
    _run(ref, "zyx", monkeypatch=monkeypatch)
    s = _setup(str(tmp_path / "ovl"))
    with monkeypatch.context() as m:
        _fail_decon(m, 5)
        with pytest.raises(Boom):
            _run(s, "zyx", overlap=(1, 1), monkeypatch=m)
    assert not os.path.isfile(s["flag"])
    assert all(_run(s, "zyx", overlap=(1, 1), monkeypatch=monkeypatch))
    assert os.path.isfile(s["flag"])
    same_bits(_read(s["out"]), _read(ref["out"]))


def test_a_call_with_one_task_done_finishes_with_the_other(tmp_path, monkeypatch):
    # the first task's flag exists (it is skipped, and its batches stay); the second runs
    ref = _setup(str(tmp_path / "ref"))
    _run(ref, "zyx", monkeypatch=monkeypatch)
    s = _setup(str(tmp_path / "ovl"))
    n = len(_boxes(LAYOUTS["zyx"])[1])
    first, second = list(range(n // 2)), list(range(n // 2, n))
    f1 = os.path.join(os.path.dirname(s["flag"]), f"blocks_1_{n // 2}.mat")
    f2 = os.path.join(os.path.dirname(s["flag"]), f"blocks_{n // 2 + 1}_{n}.mat")
    assert all(_run(s, "zyx", overlap=(1, 1), monkeypatch=monkeypatch, inds=first, flag=f1))
    assert _run(s, "zyx", overlap=(1, 1), monkeypatch=monkeypatch, inds=first, flag=f1) is None
    assert all(_run(s, "zyx", overlap=(1, 1), monkeypatch=monkeypatch, inds=second, flag=f2))
    same_bits(_read(s["out"]), _read(ref["out"]))


# ---------------------------------------------------------------------------------------------
# memory and threads
# ---------------------------------------------------------------------------------------------


def test_one_batch_ahead_and_one_behind(tmp_path, monkeypatch):
    # a read starts only once the decon two batches before the batch it reads has ended (the
    # decon of the batch before is starting), and a decon only once the write two batches before
    # it has ended
    from petakit5d import io

    s = _setup(str(tmp_path / "ovl"))
    inputs, regions = _boxes(LAYOUTS["zyx"])
    lock = threading.Lock()
    ev = {"decon_started": 0, "decon_ended": 0, "writes_done": 0}
    bad = []
    real_r, real_w, real_d = io.read_zarr, io.write_zarr, L._rl_batch

    def r(path, *a, **k):
        if path.endswith("in.zarr"):
            j = inputs.index(list(k["input_bbox"]))
            with lock:
                if ev["decon_ended"] < j - 1:
                    bad.append(("read", j, dict(ev)))
            time.sleep(0.02)
        return real_r(path, *a, **k)

    def w(data, path, *a, **k):
        time.sleep(0.05)
        real_w(data, path, *a, **k)
        with lock:
            ev["writes_done"] += 1

    def d(*a, **k):
        with lock:
            j = ev["decon_started"]
            if ev["writes_done"] < j - 1:
                bad.append(("decon", j, dict(ev)))
            ev["decon_started"] += 1
        out = real_d(*a, **k)
        with lock:
            ev["decon_ended"] += 1
        return out

    monkeypatch.setattr(io, "read_zarr", r)
    monkeypatch.setattr(io, "write_zarr", w)
    monkeypatch.setattr(L, "_rl_batch", d)
    assert all(_run(s, "zyx", overlap=(1, 1), monkeypatch=monkeypatch))
    assert not bad, bad
    assert ev["writes_done"] == len(regions)


def test_io_threads_split_the_tasks_cpus(monkeypatch):
    from petakit5d.core import threads

    for n, want in ((1, None), (2, (1, 1)), (3, (2, 1)), (4, (2, 2)), (8, (4, 4)), (9, (5, 4))):
        monkeypatch.setattr(threads, "resolve_threads", lambda k=None, n=n: n)
        assert B._overlap_threads(True) == want, n
        assert B._overlap_threads(False) is None, n
        if want is not None:
            assert sum(want) <= n


def test_reads_and_writes_use_their_threads(tmp_path, monkeypatch):
    # the overlapped loop's reads ahead (with their mask reads) use the reader's threads and its
    # writes (with their block MIPs) the writer's; the sequential loop's use all the task's CPUs
    from petakit5d import io
    from petakit5d.tools import mip

    seen = []
    real_r, real_w, real_m, real_e = io.read_zarr, io.write_zarr, mip.block_mips, L.masks_empty

    def m(*a, **k):
        seen.append(("mips", threading.current_thread().name, k.get("num_threads")))
        return real_m(*a, **k)

    def e(*a, **k):
        seen.append(("masks", threading.current_thread().name, k.get("num_threads")))
        return real_e(*a, **k)

    monkeypatch.setattr(mip, "block_mips", m)
    monkeypatch.setattr(L, "masks_empty", e)
    kw = {"mip_batch_size": (16, 16, 16)}

    def r(path, *a, **k):
        if path.endswith("in.zarr"):
            seen.append(("read", threading.current_thread().name, k.get("num_threads")))
        return real_r(path, *a, **k)

    def w(*a, **k):
        seen.append(("write", threading.current_thread().name, k.get("num_threads")))
        return real_w(*a, **k)

    monkeypatch.setattr(io, "read_zarr", r)
    monkeypatch.setattr(io, "write_zarr", w)
    _run(_setup(str(tmp_path / "seq"), mask_zeros=[]), "z", monkeypatch=monkeypatch, **kw)
    assert {(k, n) for k, _, n in seen} == {(k, None) for k in ("read", "write", "mips", "masks")}
    seen.clear()
    _run(
        _setup(str(tmp_path / "ovl"), mask_zeros=[]),
        "z",
        overlap=(3, 2),
        monkeypatch=monkeypatch,
        **kw,
    )
    for kind, name, n in seen:
        if kind in ("write", "mips"):
            assert name.startswith("pk5d-decon-write") and n == 2, (kind, name, n)
        elif name.startswith("pk5d-decon-read"):
            assert n == 3, (kind, name, n)
        else:  # the first batch, read before anything runs beside it
            assert n is None, (kind, name, n)
    kinds = [k for k, _, _ in seen]
    assert kinds.count("read") == kinds.count("masks") == kinds.count("mips") == 3


def test_a_cpu_task_with_overlap_still_stops_once_its_flag_exists(tmp_path, monkeypatch):
    # the every-fifth-batch check of a CPU task, with the overlapped loop: the batches deconvolved
    # until then are written before the task returns, as in the sequential loop
    outs = {}
    for name, overlap in (("seq", None), ("ovl", (1, 1))):
        s = _setup(str(tmp_path / name))
        n = []
        real = L._rl_batch

        def f(*a, s=s, n=n, real=real, **k):
            n.append(1)
            if len(n) == 5:
                open(s["flag"], "wb").close()
            return real(*a, **k)

        with monkeypatch.context() as m:
            m.setattr(L, "_rl_batch", f)
            done = _run(s, "yx", overlap=overlap, monkeypatch=m)
        assert done == [True] * 5 + [False] * 4
        assert os.path.getsize(s["flag"]) == 0, "the task wrote its flag"
        _no_io_threads()
        outs[name] = _read(s["out"])
    same_bits(outs["ovl"], outs["seq"])
    _, regions = _boxes(LAYOUTS["yx"])
    r = regions[5]
    assert not np.any(outs["ovl"][r[0] : r[3], r[1] : r[4], r[2] : r[5]])


def test_a_cpu_task_does_not_look_for_its_flag_after_a_masked_batch(tmp_path, monkeypatch):
    # as MATLAB's loop, which continues before the check: the fifth batch is outside the masks,
    # so the flag another job made during the fourth is not seen, and the task does all nine
    for name, overlap in (("seq", None), ("ovl", (1, 1))):
        s = _setup(str(tmp_path / name), mask_zeros=MASKED)
        n = []
        real = L._rl_batch

        def f(*a, s=s, n=n, real=real, **k):
            n.append(1)
            if len(n) == 4:
                open(s["flag"], "wb").close()
            return real(*a, **k)

        with monkeypatch.context() as m:
            m.setattr(L, "_rl_batch", f)
            done = _run(s, "yx", overlap=overlap, monkeypatch=m)
        assert done == [True] * 9, name
        assert os.path.getsize(s["flag"]) > 0, "the task did not write its flag"
        _no_io_threads()


# ---------------------------------------------------------------------------------------------
# the I/O threads' GPU set-up, and the memory for a batch's second run
# ---------------------------------------------------------------------------------------------


class _Result:
    """a batch's result left in GPU memory"""

    def __init__(self, shape):
        self.shape, self.dropped = shape, False

    def drop(self):
        self.dropped = True


@pytest.mark.parametrize("thread", ["read", "write"])
def test_a_failed_gpu_set_up_of_an_io_thread_is_the_tasks_error(tmp_path, monkeypatch, thread):
    # (as a pool's initializer it failed the task with "A thread initializer failed" alone)
    from petakit5d.gpu import io as gio

    s = _setup(str(tmp_path / "ovl"))

    def use_device(self):
        if threading.current_thread().name.startswith(f"pk5d-decon-{thread}"):
            raise Boom("no context on the GPU")

    monkeypatch.setattr(B._GPUIO, "use_device", use_device)
    results = []
    if thread == "write":
        real = L._rl_batch

        def on_gpu(*a, **k):
            results.append(_Result(real(*a, **k).shape))
            return results[-1]

        monkeypatch.setattr(L, "_rl_batch", on_gpu)
        monkeypatch.setattr(gio, "is_result", lambda a: isinstance(a, _Result))
    with pytest.raises(Boom, match="no context on the GPU"):
        _run(s, "zyx", overlap=(1, 1), monkeypatch=monkeypatch)
    assert not os.path.isfile(s["flag"])
    assert thread == "read" or results[0].dropped
    _no_io_threads()


@pytest.mark.parametrize("fits", [True, False])
def test_a_batch_run_again_gets_the_memory_of_kept_otfs_and_plans(tmp_path, monkeypatch, fits):
    # a GPU task's batch that ran out of memory: the OTFs and FFT plans kept from batches of other
    # sizes go before its second run
    from types import SimpleNamespace

    from petakit5d.decon import rl_gpu
    from petakit5d.gpu import fft
    from petakit5d.kernels.decon_gpu import GPUOutOfMemoryError

    s = _setup(str(tmp_path / "s"))
    monkeypatch.setattr(fft, "_plans", type(fft._plans)())
    monkeypatch.setattr(rl_gpu, "_CACHE", {})
    real, seen = L._rl_batch, []

    def decon(rawdata, out_fn, psf_fn, xy, dz, dz_psf, box, kw):
        seen.append((len(fft._plans), len(rl_gpu._CACHE)))
        if len(seen) == 3 or (len(seen) == 4 and not fits):
            raise GPUOutOfMemoryError("parallel:gpu:array:OOM", "Out of memory on device")
        fft._plans[(0, "complex", len(seen))] = SimpleNamespace(work_bytes=1, closed=False)
        rl_gpu._CACHE["simplified"] = SimpleNamespace(otfs=())
        return real(rawdata, out_fn, psf_fn, xy, dz, dz_psf, box, {**kw, "use_gpu": False})

    monkeypatch.setattr(L, "_rl_batch", decon)
    if fits:
        assert all(_run(s, "zyx", overlap=(1, 1), monkeypatch=monkeypatch, use_gpu=True))
    else:
        with pytest.raises(GPUOutOfMemoryError, match="does not fit on the GPU"):
            _run(s, "zyx", overlap=(1, 1), monkeypatch=monkeypatch, use_gpu=True)
    assert seen[:4] == [(0, 0), (1, 1), (2, 1), (0, 0)]


# ---------------------------------------------------------------------------------------------
# a GPU task
# ---------------------------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", [np.uint16, np.float32], ids=["uint16", "single"])
def test_gpu_task_overlapped_loop_writes_the_sequential_result(tmp_path, monkeypatch, dtype):
    from petakit5d.core import threads

    monkeypatch.setattr(threads, "resolve_threads", lambda k=None: 4)
    real = B._overlap_threads
    kw = {"save_16bit": dtype == np.uint16, "use_gpu": True, "mip_batch_size": (16, 16, 16)}
    seq = _setup(str(tmp_path / "seq"), dtype, mask_zeros=MASKED)
    ovl = _setup(str(tmp_path / "ovl"), dtype, mask_zeros=MASKED)
    assert all(_run(seq, "yx", monkeypatch=monkeypatch, **kw))
    assert real(True) == (2, 2)
    assert all(_run(ovl, "yx", overlap=real(True), monkeypatch=monkeypatch, **kw))
    same_bits(_read(ovl["out"]), _read(seq["out"]))
    m_seq, m_ovl = _flag_mips(seq["flag"]), _flag_mips(ovl["flag"])
    for k in m_seq:
        for x, y in zip(
            np.asarray(m_seq[k], dtype=object).reshape(-1),
            np.asarray(m_ovl[k], dtype=object).reshape(-1),
            strict=True,
        ):
            same_bits(x, y)
    _no_io_threads()
