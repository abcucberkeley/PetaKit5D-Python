"""The large-file deskew/rotation's blocks on a GPU (``gpu_job``: ``deskew_rotate.gpu``,
``kernels.deskew_gpu``): the CPU path's voxels, metadata, chunk files (all-zero chunks left out)
and MIPs.

Without a GPU: the kernel's tables with its sums written out in NumPy give the CPU kernel's bits;
with stand-ins for the GPU's reads, kernel and writes, a block task's parts, their MIPs and every
fallback (no GPU, no room, a failed read, kernel, write or MIP, a CUDA error of the set-up or the
clean-up, a small batch) end in the CPU path's files, without a hang, and
``PETAKIT5D_GPU_IO=required`` raises instead; the option reaches the blocks and is off by default.

With a GPU (``-m gpu``): the kernel against the CPU kernel on random volumes of 1 to 40 rows (the
CPU's pairs of 16 rows and the rest), and whole files with the GPU path required, with the CPU
writer (``read``), out of memory and after a failed write.
"""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deskew_rotate"))

import gpu_io_helpers as H  # noqa: E402
from test_zero_chunks import temporary_result  # noqa: E402

from petakit5d import io  # noqa: E402
from petakit5d.deskew_rotate import deskew_rotate_dataset, deskew_rotate_zarr  # noqa: E402
from petakit5d.deskew_rotate import gpu as G  # noqa: E402
from petakit5d.deskew_rotate.geometry import deskew_rotate_geometry  # noqa: E402
from petakit5d.gpu import io as gio  # noqa: E402
from petakit5d.gpu import zarr as gzarr  # noqa: E402
from petakit5d.kernels import deskew as K  # noqa: E402
from petakit5d.kernels import deskew_gpu as KG  # noqa: E402
from petakit5d.testing.synth import CounterRNG  # noqa: E402
from petakit5d.tools import mip  # noqa: E402

SKEW, PX = 32.45, 0.108
NAME = "scan_CamA_ch0_0000t"
RAW = (29, 75, 61)
KW = {
    "skew_angle": SKEW,
    "reverse": True,
    "batch_size": (1024, 32, 1024),
    "block_size": (8, 16, 16),  # (some chunks outside the data)
    "parse_cluster": False,
}


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    H.fresh_state(monkeypatch)
    monkeypatch.delenv("PETAKIT5D_GPU_IO", raising=False)


def _data(shape, kind="random", seed=1):
    if kind == "zero":
        return np.zeros(shape, np.uint16)
    if kind == "full":
        return np.full(shape, 65535, np.uint16)
    top = 65536 if kind == "random" else 300
    a = CounterRNG(seed, "gpu_deskew").integers(0, top, shape, dtype=np.int64)
    return a.astype(np.uint16)


def _case(shape, dz, reverse, box=None):
    """(the kernel's arguments after the volume or its shape)"""
    g = deskew_rotate_geometry(shape, SKEW, dz, PX, reverse=reverse)
    assert g.use_fast_method and g.do_interp
    return g.x_step, g.int_stepsize, reverse, g.tmat, box or (0, 0, 0, *g.out_size)


def _cpu(vol, case):
    """the CPU kernel of the large-file blocks (MATLAB's layout), as (z, y, x)"""
    v = np.ascontiguousarray(vol.transpose(0, 2, 1))
    out = K.skewed_space_interp_volume_deskew_rotate_warp_matlab_layout(v, *case, True)
    return out.transpose(0, 2, 1)


# ---------------------------------------------------------------------------------------------
# the tables (no GPU)
# ---------------------------------------------------------------------------------------------


def _u16(v):
    return np.clip((v + np.float32(0.5)).astype(np.int64), 0, 65535).astype(np.float32)


def _sum4(a, b, c, d, n):
    """the CPU's order of the sums along the rows: pairs in the first floor(n / 16) * 16"""
    m = n - n % 16
    s = ((a + b) + c) + d
    s[:m] = ((a + b) + (c + d))[:m]
    return s


def _by_tables(vol, case):
    """skewed_warp.cu's voxels in NumPy, for boxes of all rows"""
    xstep, step, rev, t, box = case
    nz, ny, nx = vol.shape
    oz, oy, ox = (box[q + 3] - box[q] for q in range(3))
    tb = KG.warp_tables(
        nz, nx, xstep, step, rev, t, (np.float32(box[2]), np.float32(box[0])), (ox, oz)
    )
    xa = int(np.ceil(xstep))
    f = vol.astype(np.float32)

    def value(k, x):
        g = tb["grid"][k]
        if g["original"]:
            return f[g["zorg"], :, x]
        low = x < xa - g["s"]
        high = not low and x >= nx - g["t"] - 1
        ca, cb = (x + g["s"] - xa, x + g["t"]) if rev else (x + g["s"], x + g["t"] - xa)
        use_a, use_b = (not low, not high) if rev else (not high, not low)
        zero = np.zeros(ny, np.float32)
        a, b = f[g["zorg"]], f[min(g["zorg"] + 1, nz - 1)]
        a0, a1 = (a[:, ca] * g["c00"], a[:, ca + 1] * g["c01"]) if use_a else (zero, zero)
        b0, b1 = (b[:, cb] * g["c10"], b[:, cb + 1] * g["c11"]) if use_b else (zero, zero)
        return _u16(_sum4(a0, a1, b0, b1, ny))

    one = np.float32(1)
    out = np.zeros((oz, oy, ox), np.uint16)
    for z in range(oz):
        c, wy = tb["cols"][z], tb["wy"][z]
        for x in range(ox):
            k, wz = tb["z0"][z, x], tb["wz"][z, x]
            if c < 0 or k < 0:
                continue
            s = _sum4(
                value(k, c) * ((one - wy) * (one - wz)),
                value(k + 1, c) * ((one - wy) * wz),
                value(k, c + 1) * (wy * (one - wz)),
                value(k + 1, c + 1) * (wy * wz),
                ny,
            )
            out[z, :, x] = _u16(s)
    return out


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("dz", [0.3, 0.35, 0.5, 1.0])
def test_tables_give_the_cpu_kernels_bits(dz, reverse):
    vol = _data((9, 21, 23))
    case = _case(vol.shape, dz, reverse)
    assert KG._GRID.itemsize == 32
    np.testing.assert_array_equal(_by_tables(vol, case), _cpu(vol, case))
    z1, y1, x1 = case[-1][3:]
    case = (*case[:-1], (2, 0, 5, z1 - 1, y1, x1 - 3))
    np.testing.assert_array_equal(_by_tables(vol, case), _cpu(vol, case))


def test_a_coordinate_on_the_last_voxel_is_inside():
    lo, w = KG._coordinates(np.array([-0.1, 0.0, 2.5, 3.0, 3.1]), 4)
    assert lo.tolist() == [-1, 0, 2, 2, -1]
    assert w[3] == np.float32(1 - 1e-9)
    assert KG._coordinates(np.array([0.0]), 1)[0].tolist() == [-1]


def test_a_grid_slice_just_below_a_raw_one_is_that_one():
    assert 49 * (1 / 49) < 1
    g = KG._grid_slices(3, 4.5, 1 / 49, True)
    assert g["original"][49] == 1 and g["zorg"][49] == 1
    assert int(g["original"].sum()) == 3


@pytest.mark.parametrize("batch_y", [16, 24, 48, 1000])
@pytest.mark.parametrize("cuts", [(), (48,), (48, 64), (56, 57, 90)])
def test_part_mips_merge_to_the_blocks(batch_y, cuts):
    box = [0, 32, 5, 7, 101, 28]
    a = _data((7, 69, 23))
    mbs = (3, batch_y, 9)
    edges = [32, *cuts, 101]
    boxes = [[0, p, 5, 7, q, 28] for p, q in zip(edges, edges[1:], strict=False)]
    parts = [mip.block_mips(a[:, b[1] - 32 : b[4] - 32], b, mbs, "uint16") for b in boxes]
    got = G.merge_part_mips(boxes, parts, batch_y)
    for x, y in zip(got, mip.block_mips(a, box, mbs, "uint16"), strict=True):
        np.testing.assert_array_equal(x, y)


# ---------------------------------------------------------------------------------------------
# whole files
# ---------------------------------------------------------------------------------------------


def _input(folder, layout="native", raw=RAW):
    folder = Path(folder)
    folder.mkdir(parents=True)
    fn = str(folder / f"{NAME}.zarr")
    if layout == "matlab":
        H.write_matlab_zarr(fn, _data(raw), (16, 32, 32))
    else:
        io.write_zarr(_data(raw), fn, block_size=(16, 32, 32))
    return fn


def _run(folder, layout="native", dz=0.5, raw=RAW, **kw):
    deskew_rotate_zarr(_input(folder, layout, raw), PX, dz, **{**KW, **kw})
    return Path(folder) / "DSR"


def _in_time(fn, *a, seconds=90, **kw):
    """``fn``'s result or error; a hang fails the test (its thread is left behind)"""
    got = []

    def call():
        try:
            got.append((fn(*a, **kw), None))
        except BaseException as e:  # noqa: BLE001
            got.append((None, e))

    t = threading.Thread(target=call, daemon=True)
    t.start()
    t.join(seconds)
    if not got:
        pytest.fail(f"not done after {seconds} s: a hang")
    if got[0][1] is not None:
        raise got[0][1]
    return got[0][0]


def _same(a, b, zarr_bytes=False):
    """the results of two runs: the zarr's metadata, chunk files and voxels, the MIP files"""
    x, y = a / f"{NAME}.zarr", b / f"{NAME}.zarr"
    assert sorted(os.listdir(a)) == sorted(os.listdir(b))
    files = sorted(os.listdir(x))
    assert files == sorted(os.listdir(y))
    assert (x / ".zarray").read_bytes() == (y / ".zarray").read_bytes()
    u, v = io.read_zarr(str(x)), io.read_zarr(str(y))
    assert u.dtype == v.dtype and np.count_nonzero(u)
    np.testing.assert_array_equal(u, v)
    if zarr_bytes:
        assert all((x / f).read_bytes() == (y / f).read_bytes() for f in files)
    mips = sorted(f.name for f in (a / "MIPs").glob("*.tif"))
    assert len(mips) == 3
    assert sorted(os.listdir(a / "MIPs")) == sorted(os.listdir(b / "MIPs"))
    for f in mips:
        assert (a / "MIPs" / f).read_bytes() == (b / "MIPs" / f).read_bytes()


class _CUDAError(Exception):
    pass


class _StandIns:
    """the GPU's reads, kernel, writes and block MIPs by the CPU's functions; ``fail[what]``: the
    calls (1, 2, ...) of ``what`` that fail, and how"""

    def __init__(self, monkeypatch, tmp_path):
        self.calls = {"read": 0, "kernel": 0, "write": 0, "mips": 0, "cpu": 0, "closed": 0}
        self.fail: dict = {}
        self.boxes: list = []
        self.free = 1 << 40
        from petakit5d.decon import rl_gpu
        from petakit5d.deskew_rotate import volume
        from petakit5d.gpu import memory

        me = self

        class Kernel:
            def __init__(self, shape, xstep, step, reverse, tmat, box, *, like=None):
                self.args = (xstep, step, reverse, tmat, box)
                self.out_shape = tuple(box[q + 3] - box[q] for q in range(3))

            def __call__(self, vol, rows):
                me.count("kernel")
                return H.FakeArray(np.ascontiguousarray(_cpu(vol.a, self.args)[:, slice(*rows)]))

        def read_box(path, box, *, ahead=False, num_threads=None):
            if me.count("read"):
                return None
            return gio.DeviceTile(H.FakeArray(io.read_zarr(path, input_bbox=box)), path, ahead)

        def write_region(result, path, box, threads, stream, timed=True, sparse=False):
            if me.count("write"):
                return False
            me.boxes.append(list(box))
            io.write_zarr(
                result.array.a,
                path,
                bbox=box,
                create=False,
                sparse_data=sparse,
                num_threads=threads,
            )
            return True

        def block_mips(a, box, mbs, stream=None):
            me.count("mips")
            return mip.block_mips(a.a, box, mbs, "uint16")

        real = volume.deskew_rotate_volume_matlab_layout

        def cpu(*a, **k):
            me.calls["cpu"] += 1
            return real(*a, **k)

        fake = H.fake_cupy()
        fake.cuda.Device = lambda i=0: type("D", (), {"id": 0, "use": lambda self: None})()
        self.cupy = fake
        monkeypatch.setenv("PETAKIT5D_GPU_IO_MIN_BYTES", "0")
        monkeypatch.setattr(volume, "deskew_rotate_volume_matlab_layout", cpu)
        monkeypatch.setattr(G, "_unusable", lambda: "")
        monkeypatch.setattr(G, "_WRITERS", 1)  # (the calls in one order)
        monkeypatch.setattr(G, "_gpu_errors", lambda: (MemoryError, _CUDAError))
        monkeypatch.setattr(gio, "cupy", lambda: fake)
        monkeypatch.setattr(gio, "write_region", write_region)
        monkeypatch.setattr(gio, "block_mips", block_mips)
        monkeypatch.setattr(gio, "device_result", gio.DeviceResult)
        monkeypatch.setattr(gio, "retire", lambda a: None)
        monkeypatch.setattr(gzarr, "write_usable", lambda: (True, "", False))
        monkeypatch.setattr(gzarr, "read_box", read_box)
        monkeypatch.setattr(KG, "SkewedWarp", Kernel)
        monkeypatch.setattr(rl_gpu, "_to_host", lambda a: a.get())
        monkeypatch.setattr(memory, "available_bytes", lambda: self.free)
        self.kept = 0  # bytes this process keeps for later calls
        monkeypatch.setattr(memory, "release_cached", self.release)

    def release(self, *, plans=False):
        if plans:
            self.free, self.kept = self.free + self.kept, 0
        else:
            self.count("closed")

    def count(self, what):
        """counts the call; True where it is to fail by its return value"""
        self.calls[what] += 1
        how = self.fail.get(what, {}).get(self.calls[what])
        if isinstance(how, BaseException):
            raise how
        return how is not None


@pytest.fixture
def stand_ins(monkeypatch, tmp_path):
    return _StandIns(monkeypatch, tmp_path)


# (75 rows in batches of 32, chunks of 16 rows: parts of one chunk with a small _PART)
@pytest.mark.parametrize("part, parts", [(1, 5), (1 << 30, 3)], ids=["chunks", "batches"])
@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"input_bbox": (1, 3, 2, 28, 72, 60)},
        {"save_mip": False},
        {"save_zero_chunks": True},
    ],
)
@pytest.mark.parametrize("writers", [1, 2])
def test_blocks_write_the_cpu_paths_files(
    tmp_path, stand_ins, monkeypatch, part, parts, kw, writers
):
    monkeypatch.setattr(G, "_WRITERS", writers)
    monkeypatch.setattr(G, "_PART", part)
    b = _run(tmp_path / "gpu", gpu_job=True, **kw)
    assert stand_ins.calls["cpu"] == 0 and stand_ins.calls["closed"] == 1
    assert stand_ins.calls["read"] == 3
    assert stand_ins.calls["kernel"] == stand_ins.calls["write"] == parts
    rows = sorted((q[1], q[4]) for q in stand_ins.boxes)
    assert rows[0][0] == 0 and all(p[1] == q[0] for p, q in zip(rows, rows[1:], strict=False))
    assert all(q[0] % 16 == 0 for q in rows), "a chunk was written in two parts"
    a = _run(tmp_path / "cpu", **kw)
    if kw.get("save_mip", True):
        _same(a, b)
    else:
        x, y = (d / f"{NAME}.zarr" for d in (a, b))
        assert sorted(os.listdir(x)) == sorted(os.listdir(y))
        np.testing.assert_array_equal(io.read_zarr(str(x)), io.read_zarr(str(y)))


OOM, CUDA = MemoryError("out of memory to allocate"), _CUDAError("an illegal address")


@pytest.mark.parametrize(
    "fail, cpu",
    [
        ({"read": {2: "none", 3: "none"}}, 1),  # (the read ahead and the one after it)
        ({"read": {2: "none"}}, 0),
        ({"read": {1: CUDA}}, 3),
        ({"kernel": {1: OOM}}, 3),
        ({"kernel": {4: OOM}}, 2),
        ({"write": {2: "off"}}, 0),
        ({"write": {1: "off", 2: "off", 3: "off", 4: "off", 5: "off"}}, 0),
        ({"write": {5: CUDA}}, 1),
        ({"mips": {3: OOM}}, 0),
        ({"mips": {5: CUDA}}, 1),
    ],
    ids=lambda v: "-".join(f"{k}{sorted(x)}" for k, x in v.items()) if isinstance(v, dict) else "",
)
def test_failures_end_in_the_cpu_paths_files(tmp_path, stand_ins, monkeypatch, capsys, fail, cpu):
    monkeypatch.setattr(G, "_PART", 1)
    stand_ins.fail = fail
    b = _run(tmp_path / "gpu", gpu_job=True)
    assert stand_ins.calls["cpu"] == cpu and stand_ins.calls["closed"] == 1
    errors = any(isinstance(e, Exception) for f in fail.values() for e in f.values())
    out = capsys.readouterr().out
    assert ("batches are deskewed and rotated on the CPU" in out) == (errors and cpu > 0)
    unread = "the batch's input was not read into GPU memory"
    assert out.count(unread) == (cpu > 0 and not errors)
    _same(_run(tmp_path / "cpu"), b)


@pytest.mark.parametrize("writers", [1, 2, 4])
def test_a_write_that_fails_early_leaves_no_batch_out(tmp_path, stand_ins, monkeypatch, writers):
    """a CUDA error in a writer thread while later batches may be on their way"""
    monkeypatch.setattr(G, "_WRITERS", writers)
    monkeypatch.setattr(G, "_PART", 1)
    stand_ins.fail = {"write": {1: CUDA}}
    b = _run(tmp_path / "gpu", gpu_job=True)
    assert stand_ins.calls["cpu"] >= 1
    _same(_run(tmp_path / "cpu"), b)


def _set_up_error(stand_ins, monkeypatch, what):
    """a CUDA error outside the reads, the kernel and the writes"""
    from petakit5d.gpu import memory

    def error(*a, **k):
        raise CUDA

    if what == "stream":
        monkeypatch.setattr(stand_ins.cupy.cuda, "Stream", error)
    elif what == "use":
        device = type("D", (), {"id": 0, "use": error})
        monkeypatch.setattr(stand_ins.cupy.cuda, "Device", lambda i=0: device())
    elif what == "device":
        monkeypatch.setattr(stand_ins.cupy.cuda, "Device", error)
    elif what == "memory":
        monkeypatch.setattr(memory, "available_bytes", error)
    elif what == "writes":
        monkeypatch.setattr(gzarr, "write_usable", error)
    elif what == "event":
        monkeypatch.setattr(gio, "device_result", error)
    elif what == "retire":
        monkeypatch.setattr(gio, "retire", error)


@pytest.mark.parametrize("mode", ["auto", "required"])
@pytest.mark.parametrize("slots", [1, 2, 3])
@pytest.mark.parametrize("what", ["stream", "use", "device", "memory", "writes", "event", "retire"])
def test_a_cuda_error_of_the_set_up(tmp_path, stand_ins, monkeypatch, capsys, what, slots, mode):
    """in the threads (their device and streams), the plan, the write's check and the events: the
    CPU path's files or ``required``'s error, and no wait for a thread that has ended"""
    monkeypatch.setenv("PETAKIT5D_GPU_IO", mode)
    monkeypatch.setattr(G, "_PART", 1)
    monkeypatch.setattr(G, "_WRITERS", 2)
    plan = G.GPUBatches._plan

    def planned(self):
        ok = plan(self)
        self._n_slots, self._n_writers = slots, max(1, slots - 1)
        self._read_ahead = slots > 1
        return ok

    monkeypatch.setattr(G.GPUBatches, "_plan", planned)
    _set_up_error(stand_ins, monkeypatch, what)
    if mode == "required":
        with pytest.raises(gio.GPUIORequiredError, match="an illegal address"):
            _in_time(_run, tmp_path / "gpu", gpu_job=True)
        assert stand_ins.calls["cpu"] == 0
        return
    b = _in_time(_run, tmp_path / "gpu", gpu_job=True)
    out = capsys.readouterr().out
    assert "batches are deskewed and rotated on the CPU" in out and "an illegal address" in out
    assert stand_ins.calls["cpu"] == 3
    _same(_run(tmp_path / "cpu"), b)


def test_the_threads_use_the_tasks_gpu(tmp_path, stand_ins, monkeypatch):
    """(a new thread's current GPU is the first one)"""
    current = threading.local()

    class Device:
        def __init__(self, i=None):
            self.id = 1 if i is None else i  # (the task's: 1)

        def use(self):
            current.id = self.id

    monkeypatch.setattr(stand_ins.cupy.cuda, "Device", Device)
    main, seen = threading.get_ident(), []

    def watch(module, name):
        real = getattr(module, name)

        def f(*a, **k):
            if threading.get_ident() != main:
                seen.append((name, getattr(current, "id", 0)))
            return real(*a, **k)

        monkeypatch.setattr(module, name, f)

    watch(gzarr, "read_box")
    watch(gio, "write_region")
    _run(tmp_path / "gpu", gpu_job=True)
    assert set(seen) == {("read_box", 1), ("write_region", 1)}


@pytest.mark.parametrize("mode", ["auto", "required"])
def test_a_cuda_error_at_the_end_fails_no_task(tmp_path, stand_ins, monkeypatch, capsys, mode):
    from petakit5d.gpu import memory

    def error():
        raise CUDA

    monkeypatch.setenv("PETAKIT5D_GPU_IO", mode)
    monkeypatch.setattr(memory, "release_cached", error)
    b = _in_time(_run, tmp_path / "gpu", gpu_job=True)
    assert "was not given back (_CUDAError: an illegal address)" in capsys.readouterr().out
    assert stand_ins.calls["cpu"] == 0 and stand_ins.calls["kernel"] == 3
    _same(_run(tmp_path / "cpu"), b)
    # (and it hides no other error)
    stand_ins.fail = {"write": dict.fromkeys(range(1, 100), OSError(28, "No space left"))}
    with pytest.raises(OSError, match="No space left"):
        _in_time(_run, tmp_path / "full", gpu_job=True)


@pytest.mark.parametrize("mode", ["auto", "required"])
@pytest.mark.parametrize("small", ["all", "last"])
def test_batches_below_the_size_bound(tmp_path, stand_ins, monkeypatch, capsys, small, mode):
    """the CPU path's, with one line; ``required`` raises only when all are small, before any
    work"""
    n = 2 * RAW[0] * RAW[2]  # (a row; the batches have 33, 34 and 12 of them)
    bound = n * (13 if small == "last" else 35)
    monkeypatch.setenv("PETAKIT5D_GPU_IO", mode)
    monkeypatch.setenv("PETAKIT5D_GPU_IO_MIN_BYTES", str(bound))
    read = gzarr.read_box

    def read_box(path, box, **k):  # (the real one's rule)
        return None if gzarr._file_rule(path, box) is None else read(path, box, **k)

    monkeypatch.setattr(gzarr, "read_box", read_box)
    if small == "all":
        monkeypatch.setattr(G, "_unusable", lambda: pytest.fail("a GPU was asked"))
    if mode == "required" and small == "all":
        with pytest.raises(gio.GPUIORequiredError, match="MiB of a GPU read"):
            _in_time(_run, tmp_path / "gpu", gpu_job=True)
        assert stand_ins.calls["cpu"] == stand_ins.calls["read"] == 0
        return
    b = _in_time(_run, tmp_path / "gpu", gpu_job=True)
    assert capsys.readouterr().out.count("MiB of a GPU read); the results are the same") == 1
    assert stand_ins.calls["cpu"] == (1 if small == "last" else 3)
    assert stand_ins.calls["kernel"] == (2 if small == "last" else 0)
    _same(_run(tmp_path / "cpu"), b)


def test_an_input_too_small_for_the_kernel(tmp_path, stand_ins, monkeypatch, capsys):
    """(an x step of 3.9 needs 6 columns, one of 13.3 16; and one slice is read as an image)"""
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    raw = (29, 75, 14)
    b = _run(tmp_path / "gpu", raw=raw, dz=1.7, gpu_job=True)
    assert "on the CPU (the input is too small for the GPU kernel)" in capsys.readouterr().out
    assert stand_ins.calls["kernel"] == stand_ins.calls["read"] == 0
    _same(_run(tmp_path / "cpu", raw=raw, dz=1.7), b, zarr_bytes=True)
    for shape, small in (((29, 34, 5), 1), ((1, 34, 61), 1), ((29, 34, 6), 0), ((2, 34, 61), 0)):
        out = str(tmp_path / "out.zarr")
        io.create_zarr(out, data_size=(40, 96, 80), block_size=(16, 16, 16), dtype="uint16")
        got, why = G.open_batches(
            out,
            out,
            [(0, 0, 0, *shape)],
            [(0, 0, 0, 8, 34, 8)],
            [(0, 0, 0, 8, 34, 8)],
            angle=SKEW,
            dz=0.5,
            xy_pixel_size=PX,
            reverse=True,
            mip_batch_size=None,
            num_threads=2,
            sparse=True,
            dtype="uint16",
            out_dtype="uint16",
            save_16bit=True,
            flip_zstack=False,
            interp_method="linear",
            resample_factor=None,
            batch_rows=None,
        )
        assert (got is None) == bool(small) and ("too small" in why) == bool(small)
        if got is not None:
            got.close()


def test_required_raises_for_a_large_batch_that_is_not_read(tmp_path, stand_ins, monkeypatch):
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    stand_ins.fail = {"read": dict.fromkeys(range(1, 100), "none")}
    with pytest.raises(gio.GPUIORequiredError, match="was not read into GPU memory"):
        _in_time(_run, tmp_path / "gpu", gpu_job=True)
    assert stand_ins.calls["cpu"] == 0


@pytest.mark.parametrize("what", ["read", "kernel", "write"])
def test_required_raises_instead(tmp_path, stand_ins, monkeypatch, what):
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    # (the job framework tries a failed task again)
    stand_ins.fail = {what: dict.fromkeys(range(1, 100), CUDA)}
    with pytest.raises(gio.GPUIORequiredError, match="an illegal address"):
        _run(tmp_path / "gpu", gpu_job=True)
    assert stand_ins.calls["cpu"] == 0
    assert not (tmp_path / "gpu" / "DSR" / f"{NAME}.zarr").exists()


def test_a_storage_error_fails_the_task(tmp_path, stand_ins):
    stand_ins.fail = {"write": dict.fromkeys(range(1, 100), OSError(28, "No space left"))}
    with pytest.raises(OSError, match="No space left"):
        _run(tmp_path / "gpu", gpu_job=True)
    assert stand_ins.calls["cpu"] == 0
    assert not (tmp_path / "gpu" / "DSR" / f"{NAME}.zarr").exists()


def test_the_plan_fits_the_free_memory(tmp_path, stand_ins, monkeypatch):
    """smaller parts, then one writer, then no read ahead, then the CPU"""
    monkeypatch.setattr(G, "_WRITERS", 2)
    fn = _input(tmp_path / "in")
    out = str(tmp_path / "out.zarr")
    io.create_zarr(out, data_size=(40, 96, 80), block_size=(16, 16, 16), dtype="uint16")
    monkeypatch.setattr(gio, "write_need", lambda lib, n: n)
    boxes = [(0, 0, 0, 29, 34, 61), (0, 31, 0, 29, 66, 61)]
    regions = [(0, 0, 0, 40, 48, 80), (0, 48, 0, 40, 96, 80)]
    monkeypatch.setattr(gzarr, "_file_rule", lambda path, box: None)
    tile, row, extra = 2 * 29 * 35 * 61, 2 * 40 * 80, 256 << 20

    def plan(free):
        stand_ins.free = free
        g = G.GPUBatches(fn, out, boxes, regions, regions, [None, None], True, None, 2)
        g.close()
        return (g._rows, g._n_writers, g._n_slots, g._read_ahead) if g.planned else None

    base = 5 * tile + extra
    assert plan(base + tile + 5 * 48 * row) == (48, 2, 3, True)
    assert plan(base + tile + 5 * 48 * row - 1) == (16, 2, 3, True)
    assert plan(base + tile + 5 * 16 * row) == (16, 2, 3, True)
    assert plan(base + tile + 3 * 16 * row) == (16, 1, 2, True)
    assert plan(base + 2 * 16 * row) == (16, 1, 1, False)
    assert plan(base + 2 * 16 * row - 1) is None


@pytest.mark.parametrize("mode", ["auto", "required"])
def test_no_room_on_the_gpu(tmp_path, stand_ins, monkeypatch, capsys, mode):
    monkeypatch.setenv("PETAKIT5D_GPU_IO", mode)
    stand_ins.free = 1000
    if mode == "required":
        with pytest.raises(gio.GPUIORequiredError, match="GiB of GPU memory"):
            _run(tmp_path / "gpu", gpu_job=True)
        return
    b = _run(tmp_path / "gpu", gpu_job=True)
    assert "GiB of GPU memory" in capsys.readouterr().out
    assert stand_ins.calls["cpu"] == 3 and stand_ins.calls["read"] == 0
    _same(_run(tmp_path / "cpu"), b, zarr_bytes=True)


@pytest.mark.parametrize("room", [True, False])
def test_the_memory_an_earlier_decon_keeps_is_given_back(tmp_path, stand_ins, monkeypatch, room):
    """(a decon's OTFs and FFT plans stay on the GPU in local mode) only when no plan fits"""
    from types import SimpleNamespace

    from petakit5d.decon import rl_gpu

    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    monkeypatch.setattr(rl_gpu, "_CACHE", {"omw": SimpleNamespace(otfs=())})
    stand_ins.kept = 1 << 40
    stand_ins.free = 1 << 40 if room else 1000
    b = _run(tmp_path / "gpu", gpu_job=True)
    assert stand_ins.calls["kernel"] == 3 and stand_ins.calls["cpu"] == 0
    assert bool(rl_gpu._CACHE) == bool(stand_ins.kept) == room
    _same(_run(tmp_path / "cpu"), b)


def test_no_usable_gpu(tmp_path, monkeypatch, capsys):
    from petakit5d.gpu import device

    def none(*a, **k):
        raise device.GPUUnavailableError("No GPU is found.")

    monkeypatch.setattr(device, "select_device", none)
    monkeypatch.setenv("PETAKIT5D_GPU_IO_MIN_BYTES", "0")
    b = _run(tmp_path / "gpu", gpu_job=True)
    assert "on the CPU (No GPU is found.)" in capsys.readouterr().out
    _same(_run(tmp_path / "cpu"), b, zarr_bytes=True)
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    with pytest.raises(gio.GPUIORequiredError, match="No GPU is found"):
        _run(tmp_path / "required", gpu_job=True)


def test_the_switch_off_never_asks_for_a_gpu(tmp_path, monkeypatch):
    from petakit5d.gpu import device

    monkeypatch.setenv("PETAKIT5D_GPU_IO", "off")
    monkeypatch.setattr(device, "select_device", lambda *a, **k: pytest.fail("a GPU was asked"))
    _same(_run(tmp_path / "cpu"), _run(tmp_path / "gpu", gpu_job=True), zarr_bytes=True)


@pytest.mark.parametrize(
    "kw, dz, why",
    [
        ({"save_16bit": False}, 0.5, "uint16"),
        ({"interp_method": "cubic"}, 0.5, "linearly"),
        ({"resample_factor": (1.5, 1.5, 1.5)}, 0.5, "resample"),
        ({"flip_zstack": True}, 0.5, "flip"),
        ({}, 0.2, "skewed space"),
    ],
)
def test_options_without_a_gpu_kernel_run_on_the_cpu(tmp_path, monkeypatch, capsys, kw, dz, why):
    """also under ``required``, without looking for a GPU"""
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    monkeypatch.setattr(G, "_unusable", lambda: pytest.fail("a GPU was asked"))
    b = _run(tmp_path / "gpu", dz=dz, gpu_job=True, **kw)
    out = capsys.readouterr().out
    assert "are deskewed and rotated on the CPU" in out and why in out
    _same(_run(tmp_path / "cpu", dz=dz, **kw), b, zarr_bytes=True)


# ---------------------------------------------------------------------------------------------
# the option
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("gpu", [False, True])
@pytest.mark.parametrize("parfor", [False, True])
def test_the_option_reaches_the_blocks(tmp_path, monkeypatch, gpu, parfor):
    from petakit5d.jobs import framework

    seen = {}

    def run_tasks(inputs, outputs, tasks, **kw):
        seen.update(kw, tasks=tasks)
        return [False] * len(tasks)

    monkeypatch.setattr(framework, "run_tasks", run_tasks)
    kw = {"gpu_job": True, "gpu_config_file": "gpu.json"} if gpu else {}
    with pytest.raises(RuntimeError, match="not finished"):
        _run(tmp_path / "a", config_file="cpu.json", parse_parfor=parfor, **kw)
    assert [t.kwargs.get("use_gpu") for t in seen["tasks"]] == ([True] if gpu else [None, None])
    assert bool(seen.get("gpu_job")) == gpu
    if gpu:
        assert seen["config_file"] == "gpu.json" and seen["master_compute"] is False
    assert (seen.get("cluster_type") == "parfor") == (parfor and not gpu)


@pytest.mark.parametrize("in_job", [False, True])
@pytest.mark.parametrize(
    "keys, gpus, want",
    [
        ({}, 0, False),
        ({"MasterCompute": False}, 1, False),
        ({"masterCompute": True}, 0, False),
        ({"mastercompute": True}, 1, True),
        ({"masterCompute": True, "coordinatorCompute": True}, 0, False),
    ],
)
def test_a_files_job_computes_gpu_blocks_only_with_a_gpu(
    tmp_path, monkeypatch, in_job, keys, gpus, want
):
    """on a cluster; the other values of the config file reach the jobs either way"""
    import contextlib
    import json

    from petakit5d.gpu import device
    from petakit5d.jobs import cluster, slurm
    from petakit5d.jobs.tasks import job_process

    seen = []

    def run_cluster(call):
        seen.append(dict(call.settings))
        return [False] * call.n

    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    # (Slurm is there, also on a machine without it)
    found = type("Check", (), {"parse_cluster": True})
    monkeypatch.setattr(slurm, "check_slurm_cluster", lambda *a, **k: found)
    monkeypatch.setattr(cluster, "run_cluster", run_cluster)
    monkeypatch.setattr(device, "usable_gpu_count", lambda: (gpus, "", gpus))
    cfg = tmp_path / "gpu.json"
    cfg.write_text(json.dumps({"SlurmParam": "-p gpu", "memPerCPU": 7.5, "maxCPUNum": 6, **keys}))
    with (
        job_process() if in_job else contextlib.nullcontext(),
        pytest.raises(RuntimeError, match="not finished"),
    ):
        kw = {"parse_cluster": True, "gpu_job": True, "gpu_config_file": str(cfg), "task_size": 1}
        _run(tmp_path / "a", **kw)
    assert len(seen) == 2
    for s in seen:
        assert s["master_compute"] is want and s["gpu_job"] is True
        assert (s["slurm_param"], s["mem_per_cpu"], s["max_cpu_num"]) == ("-p gpu", 7.5, 6)


@pytest.mark.parametrize("gpu", [False, True])
def test_a_files_job_asks_for_no_block_with_gpu_job(tmp_path, monkeypatch, gpu):
    from petakit5d.deskew_rotate import dataset

    class Seen(Exception):
        pass

    def resources(*a, **k):
        raise Seen(a[-2])  # (computes)

    monkeypatch.setattr(dataset, "controller_resources", resources)
    _input(tmp_path / "data")
    kw = {k: v for k, v in KW.items() if k != "skew_angle"} | {"parse_cluster": True}
    with pytest.raises(Seen) as e:
        deskew_rotate_dataset(
            [str(tmp_path / "data")],
            dz=0.5,
            xy_pixel_size=PX,
            channel_patterns=["CamA_ch0"],
            large_file=True,
            zarr_file=True,
            gpu_job=gpu,
            **kw,
        )
    assert e.value.args == (not gpu,)


def test_the_dataset_passes_it_and_keeps_its_parameter_files(tmp_path, monkeypatch, stand_ins):
    for d, kw in (("cpu", {}), ("gpu", {"gpu_job": True})):
        folder = tmp_path / d / "data"
        _input(folder)
        deskew_rotate_dataset(
            [str(folder)],
            dz=0.5,
            xy_pixel_size=PX,
            channel_patterns=["CamA_ch0"],
            large_file=True,
            zarr_file=True,
            **{k: v for k, v in KW.items() if k != "skew_angle"},
            **kw,
        )
        assert (stand_ins.calls["kernel"] > 0) == (d == "gpu")
    a, b = (tmp_path / d / "data" / "DSR" for d in ("cpu", "gpu"))
    x, y = ((d / "parameters.json").read_text() for d in (a, b))
    assert "GPU" not in y
    assert y.replace("/gpu/", "/cpu/").replace("\\/gpu\\/", "\\/cpu\\/") == x
    _same(a, b)


def test_nothing_of_the_gpu_is_loaded_without_the_option(tmp_path):
    import subprocess

    _input(tmp_path / "a")
    code = (
        "import sys\n"
        "from petakit5d.deskew_rotate import deskew_rotate_zarr\n"
        f"deskew_rotate_zarr(sys.argv[1], {PX}, 0.5, reverse=True, parse_cluster=False)\n"
        "assert 'petakit5d.deskew_rotate.gpu' not in sys.modules and 'cupy' not in sys.modules\n"
    )
    subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "a" / f"{NAME}.zarr")], check=True, timeout=300
    )


# ---------------------------------------------------------------------------------------------
# on a GPU
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def gpu(monkeypatch):
    return H.gpu_setup(monkeypatch, gzarr.usable)


@pytest.mark.gpu
@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("dz", [0.3, 0.35, 0.5, 0.77, 1.0])
def test_kernel_equals_the_cpu_kernel(gpu, dz, reverse):
    """every number of rows from 1 to 40"""
    for ny in range(1, 41):
        for kind in ("random", "small") if ny % 8 else ("random", "small", "zero", "full"):
            vol = _data((17, ny, 41), kind, ny)
            case = _case(vol.shape, dz, reverse)
            got = KG.SkewedWarp(vol.shape, *case)(gpu.asarray(vol))
            assert got.flags.c_contiguous
            np.testing.assert_array_equal(got.get(), _cpu(vol, case), err_msg=f"{ny} {kind}")


@pytest.mark.gpu
@pytest.mark.parametrize("reverse", [True, False])
def test_kernel_on_boxes_parts_and_slabs(gpu, reverse):
    """boxes that start past the first row and end past the last one, some of the box's rows at a
    time, slabs with only the rows they read, views with other strides, an output given"""
    vol = _data((23, 53, 47))
    x = gpu.asarray(vol)
    whole = _case(vol.shape, 0.5, reverse)
    z1, _, x1 = whole[-1][3:]
    first = None
    for y0, y1 in ((0, 53), (1, 52), (7, 40), (20, 53), (30, 60), (52, 53), (53, 57)):
        case = (*whole[:-1], (3, y0, 4, z1 - 2, y1, x1 - 5))
        ref = _cpu(vol, case)
        k = KG.SkewedWarp(vol.shape, *case, like=first)
        assert first is None or k._tables is first._tables
        first = k
        np.testing.assert_array_equal(k(x).get(), ref)
        for r0 in range(0, y1 - y0, 9):
            r1 = min(r0 + 9, y1 - y0)
            np.testing.assert_array_equal(k(x, (r0, r1)).get(), ref[:, r0:r1])
            a, b = min(y0 + r0, 53), min(y0 + r1, 53)
            slab = gpu.asarray(vol[:, a:b])
            np.testing.assert_array_equal(k(slab, (r0, r1), first_row=a).get(), ref[:, r0:r1])
        turned = gpu.asarray(vol.transpose(0, 2, 1).copy()).transpose(0, 2, 1)
        np.testing.assert_array_equal(k(turned).get(), ref)
        out = gpu.full((ref.shape[0], ref.shape[2], ref.shape[1]), 7, np.uint16)
        k(x, out=out.transpose(0, 2, 1))
        np.testing.assert_array_equal(out.get().transpose(0, 2, 1), ref)
    other = KG.SkewedWarp(vol.shape, *whole, like=first)
    assert other._tables is not first._tables
    np.testing.assert_array_equal(other(x).get(), _cpu(vol, whole))


@pytest.mark.gpu
def test_kernel_refuses_what_it_cannot_read(gpu):
    vol = _data((17, 30, 41))
    case = _case(vol.shape, 0.5, True)
    k = KG.SkewedWarp(vol.shape, *case)
    x = gpu.asarray(vol)
    with pytest.raises(ValueError, match="input rows"):
        k(x[:, :20])
    with pytest.raises(ValueError, match="input rows"):
        k(x[:, 5:], (0, 9), first_row=5)
    with pytest.raises(ValueError, match="not in the box"):
        k(x, (0, 31))
    with pytest.raises(TypeError, match="uint16"):
        k(x.astype(np.float32))
    with pytest.raises(ValueError, match="does not hold"):
        k(x[:, :, 1:])
    with pytest.raises(ValueError, match="ceil"):
        KG.SkewedWarp((17, 30, 5), *case)


def _spy(monkeypatch, module, name):
    calls = []
    real = getattr(module, name)

    def f(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(module, name, f)
    return calls


@pytest.mark.gpu
@pytest.mark.parametrize("layout", ["native", "matlab"])
@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("part", [1, 1 << 30], ids=["chunks", "batches"])
def test_files_from_the_gpu(gpu, tmp_path, monkeypatch, layout, reverse, part):
    monkeypatch.setattr(G, "_PART", part)
    kw = {"layout": layout, "reverse": reverse}
    a = _run(tmp_path / "cpu", **kw)
    writes = _spy(monkeypatch, gzarr, "write_region")
    b = _run(tmp_path / "gpu", gpu_job=True, **kw)
    assert len(writes) == (5 if part == 1 else 3)
    _same(a, b)
    # (the CPU writer's bytes)
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "read")
    kernels = _spy(monkeypatch, KG.SkewedWarp, "__call__")
    c = _run(tmp_path / "read", gpu_job=True, **kw)
    assert kernels and len(writes) == (5 if part == 1 else 3)
    _same(a, c, zarr_bytes=True)


@pytest.mark.gpu
def test_a_tile_whose_memory_the_read_ahead_takes_before_its_kernels_run(
    gpu, tmp_path, monkeypatch
):
    """the CPU's files where the read of the batch after next takes a tile's memory while the
    kernels that deskew and rotate the tile are still to run: it waits for them on the GPU
    (``gpu.io.retire``), else they read the other batch's data"""
    monkeypatch.setattr(G, "_PART", 1)
    kw = {"layout": "matlab", "raw": (29, 203, 61), "task_size": 7}  # (7 batches, one task)
    a = _run(tmp_path / "cpu", **kw)
    taken = H.late_kernels(monkeypatch, gpu, KG.SkewedWarp, "__call__", 0.3, first=True)
    b = _run(tmp_path / "gpu", gpu_job=True, **kw)
    # (which of the pool's blocks a read gets varies; without one of a tile the test shows nothing)
    assert len(taken) == 7 and any(taken), taken
    _same(a, b)


@pytest.mark.gpu
def test_the_default_size_bound_on_a_gpu(gpu, tmp_path, monkeypatch, capsys):
    """batches of 64 MiB and more, and a last one below it"""
    monkeypatch.delenv("PETAKIT5D_GPU_IO_MIN_BYTES")
    kw = {"raw": (40, 1300, 700), "batch_size": (1024, 1216, 1024), "block_size": (64, 64, 64)}
    # (batches, not kernel calls: a GPU with little memory computes a batch in parts)
    batches = _spy(monkeypatch, G.GPUBatches, "_compute")
    assert gio.mode() == "required"
    b = _run(tmp_path / "gpu", gpu_job=True, **kw)
    assert len(batches) == 1
    assert "below the 64 MiB of a GPU read" in capsys.readouterr().out
    _same(_run(tmp_path / "cpu", **kw), b)


@pytest.mark.gpu
@pytest.mark.parametrize("one_slot", [False, True])
@pytest.mark.parametrize("what", ["stream", "use", "end"])
def test_set_up_and_clean_up_errors_on_a_gpu(gpu, tmp_path, monkeypatch, capsys, what, one_slot):
    """CuPy's own error, in the threads and when the memory is given back"""
    from petakit5d.gpu import memory

    monkeypatch.setenv("PETAKIT5D_GPU_IO", "auto")
    monkeypatch.setattr(G, "_PART", 1)
    plan = G.GPUBatches._plan

    def planned(self):
        ok = plan(self)
        if one_slot:
            self._n_slots, self._n_writers, self._read_ahead = 1, 1, False
        return ok

    monkeypatch.setattr(G.GPUBatches, "_plan", planned)

    def error(*a, **k):
        raise gpu.cuda.runtime.CUDARuntimeError(2)  # (cudaErrorMemoryAllocation)

    if what == "end":
        monkeypatch.setattr(memory, "release_cached", error)
    else:
        init = G.GPUBatches.__init__

        def made(self, *a, **k):
            init(self, *a, **k)
            if what == "use":
                self._device = type("D", (), {"use": error})()
            else:
                cuda = type("C", (), {"Stream": error})
                self._cp = type("M", (), {"cuda": cuda})

        monkeypatch.setattr(G.GPUBatches, "__init__", made)
    b = _in_time(_run, tmp_path / "gpu", gpu_job=True, seconds=300)
    out = capsys.readouterr().out
    said = "was not given back" if what == "end" else "are deskewed and rotated on the CPU"
    assert said in out and "cudaErrorMemoryAllocation" in out
    _same(_run(tmp_path / "cpu"), b)


@pytest.mark.gpu
def test_a_block_written_again_from_the_gpu_leaves_no_old_chunk(gpu, tmp_path, monkeypatch):
    """the result an earlier try of the call left, every chunk of it nonzero"""
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "required")
    a = _run(tmp_path / "cpu")
    n = len(os.listdir(a / f"{NAME}.zarr"))
    for d, kw in (("sparse", {}), ("all", {"save_zero_chunks": True})):
        fn = _input(tmp_path / d)
        old = temporary_result(fn, PX, 0.5, gpu_job=True, **KW, **kw)
        size = io.get_image_size(str(a / f"{NAME}.zarr"))
        io.write_zarr(np.full(size, 54321, np.uint16), old, block_size=(8, 16, 16))
        every = len(os.listdir(old))
        deskew_rotate_zarr(fn, PX, 0.5, uuid="u1", gpu_job=True, **KW, **kw)
        new = tmp_path / d / "DSR" / f"{NAME}.zarr"
        assert len(os.listdir(new)) == (every if kw else n) and n < every
        np.testing.assert_array_equal(io.read_zarr(str(new)), io.read_zarr(str(a / new.name)))


@pytest.mark.gpu
def test_a_part_of_a_chunk_written_from_the_gpu(gpu, tmp_path):
    """zeros in a part of a chunk keep the rest of it; its file goes with its last value"""
    p = str(tmp_path / "a.zarr")
    io.write_zarr(np.full((8, 16, 16), 7, np.uint16), p, block_size=(8, 16, 16))
    stream = gpu.cuda.Stream()
    for rows, left in (((0, 9), 7 * 8 * 7 * 16), ((9, 16), 0)):
        z = gpu.zeros((8, rows[1] - rows[0], 16), np.uint16)
        gpu.cuda.get_current_stream().synchronize()
        assert gio.write_region(
            gio.device_result(z), p, (0, rows[0], 0, 8, rows[1], 16), 2, stream, False, sparse=True
        )
        assert int(io.read_zarr(p).sum()) == left
        assert os.path.isfile(f"{p}/0.0.0") == (left > 0)


@pytest.mark.gpu
@pytest.mark.parametrize("what", ["memory", "write", "kernel"])
def test_failures_on_a_gpu(gpu, tmp_path, monkeypatch, capsys, what):
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "auto")
    monkeypatch.setattr(G, "_PART", 1)
    if what == "memory":
        # CuPy's own error at the second part's result
        real, n = KG.SkewedWarp.__call__, []

        def call(self, *a, **k):
            n.append(1)
            if len(n) == 2:
                gpu.empty(1 << 50, np.uint8)
            return real(self, *a, **k)

        monkeypatch.setattr(KG.SkewedWarp, "__call__", call)
    elif what == "write":
        import cppzarr

        real_write = cppzarr.write_zarr

        def write(*a, stream=None, **k):
            if stream is not None:
                raise cppzarr.GpuError("a stand-in's failure")
            return real_write(*a, **k)

        monkeypatch.setattr(cppzarr, "write_zarr", write)
    else:
        monkeypatch.setattr(KG, "_modules", {})
        from petakit5d.gpu import kernels

        def broken(*a, **k):
            return kernels.load_source("this is no kernel", name="broken.cu")

        monkeypatch.setattr(kernels, "load_module", broken)
    b = _run(tmp_path / "gpu", gpu_job=True)
    out = capsys.readouterr().out
    said = "written from host memory" if what == "write" else "are deskewed and rotated on the CPU"
    assert said in out
    _same(_run(tmp_path / "cpu"), b, zarr_bytes=what == "write")


@pytest.mark.gpu
def test_after_a_decon_in_the_same_process(gpu, tmp_path, monkeypatch, capsys):
    """the GPU's free memory cut to less than a block needs beside the OTFs and FFT plans that a
    decon keeps, and to more than it needs without them: the blocks run on the GPU"""
    from petakit5d.decon import rl_gpu
    from petakit5d.gpu import fft, memory

    a = _run(tmp_path / "cpu")
    rl_gpu.clear_otf_cache()
    memory.release_cached(plans=True)
    # (a block's smallest need)
    needs = []
    plan, available = G.GPUBatches._plan, memory.available_bytes

    def planned(self):
        ok = plan(self)
        needs.append(self.need)
        return ok

    monkeypatch.setenv("PETAKIT5D_GPU_IO", "auto")
    monkeypatch.setattr(G.GPUBatches, "_plan", planned)
    monkeypatch.setattr(memory, "available_bytes", lambda: 0)
    _run(tmp_path / "none", gpu_job=True)
    monkeypatch.setattr(memory, "available_bytes", available)
    rl_gpu.decon_lucy_omw(H.frame(1, (64, 512, 512)), H.psf(), H.psf(), 1, background=100.0)
    kept = fft.cached_plan_bytes() + rl_gpu._cached_otf_bytes("omw")
    assert kept > 256 << 20
    gpu.cuda.Device().synchronize()
    memory.release_cached()
    ballast = gpu.cuda.runtime.malloc(available() - (max(needs) - kept // 2))
    # (not ``required``: with so little memory left a write may go to the CPU writer)
    batches = _spy(monkeypatch, G.GPUBatches, "_compute")
    capsys.readouterr()
    try:
        b = _run(tmp_path / "gpu", gpu_job=True)
    finally:
        gpu.cuda.runtime.free(ballast)
    assert len(batches) == 3 and "rotated on the CPU" not in capsys.readouterr().out
    _same(a, b)
