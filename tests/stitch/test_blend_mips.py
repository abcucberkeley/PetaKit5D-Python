"""The stitch's y and x MIPs made during blending (petakit5d.stitch.block, .volume, .dataset).

The blending tasks save the y, x and z MIPs of their batches in their flags for the MIP slabs
of ``tools.mip.mip_zarr`` (``mip_batch_size``), which merges them instead of reading the result
again: for MATLAB's large-data MIPs (y, x and z of a volume over half of the memory) and for
the y and x MIPs the Python-only ``mip_axis`` asks for (MATLAB has no such option). The files
must be those ``mip_zarr`` makes of the stitched result (names, classes, bits, slabs): checked
for several batch and MIP-batch layouts (batches across the edges of the slabs' batches, odd
sizes), uint16 and single (with NaN and negative values), resumed runs (flags of an earlier run
with and without the MIPs) and the tasks run from their job records (cluster mode). The z MIP
stays MATLAB's (merged from the flags' z MIPs).
"""

from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pytest

from petakit5d.core.paths import slash_path
from petakit5d.io import read_tiff, read_zarr
from petakit5d.stitch import block as SB
from petakit5d.stitch import volume as V
from petakit5d.testing.synth import CounterRNG, cut_tiles, stitch_tile_name, write_tiff
from petakit5d.tools import mip as T

PX = 0.108
NAME = "Scan_Iter_0000_0000_CamA_ch0_CAM1_stack0000_488nm_0000000msec_0000000000msecAbs"
# a 2 x 2 grid of tiles with odd sizes; the stitched volume is (31, 99, 117)
GT = (29, 97, 115)
STARTS = [(0, 0, 0), (0, 36, 0), (0, 0, 48), (0, 36, 48)]
TILE = (29, 61, 67)
SIZE = (31, 99, 117)
MERGED = "Merged the MIP slabs from the MIPs of the blocks."
NOT_MERGED = "The MIPs of the blocks can't be merged"

# (stitch batch, zarr chunks, requested MIP batch (None: mip_zarr's)): batches across the edges
# of the slab batches along each axis; one batch and one slab batch; odd sizes
LAYOUTS = {
    "across": ((16, 32, 32), (8, 16, 16), (24, 48, 40)),
    "whole": ((31, 99, 117), (16, 32, 32), None),
    "odd": ((10, 20, 50), (5, 10, 25), (15, 30, 25)),
}


def _gt(cls: str) -> np.ndarray:
    rng = CounterRNG(16, f"y16_{cls}")
    if cls == "single":
        a = (rng.uniform(GT) * 1000 - 300).astype(np.float32)
        # NaN (MATLAB's bits) in lines along each axis, and -0
        nan = np.float32(np.nan).view(np.uint32) | np.uint32(0x80000000)
        a[3, 10:40, 7] = nan.view(np.float32)
        a[5:20, 50, 60] = nan.view(np.float32)
        a[8, 70, 30:90] = nan.view(np.float32)
        a[0, 0, :5] = -0.0
        return a
    return rng.integers(1, 60000, GT).astype(np.uint16)


def _write(root: str, cls: str, gt: np.ndarray | None = None):
    tiles = cut_tiles(_gt(cls) if gt is None else gt, STARTS, TILE, (PX, PX, PX))
    fns = []
    for t in tiles:
        fn = f"{root}/{stitch_tile_name(t['idx'], 'A')}.tif"
        write_tiff(fn, t["im"])
        fns.append(fn)
    coords = np.array([t["xyz"] for t in tiles], dtype=np.float64)
    tidx = np.array([[*t["idx"], 0] for t in tiles], dtype=np.float64)
    return fns, coords, tidx


def _stitch(root: str, cls: str, layout: str, gt: np.ndarray | None = None, **kw):
    fns, coords, tidx = _write(root, cls, gt)
    batch, block, _ = LAYOUTS[layout]
    opts = {"dsr": True, "resample_type": "isotropic", "xy_pixel_size": PX, "dz": PX,
            "axis_order": "x,y,z", "xcorr_shift": False, "parse_cluster": False,
            "save_16bit": cls == "uint16", "blend_method": "feather", "batch_size": batch,
            "block_size": block}  # fmt: skip
    opts.update(kw)
    os.makedirs(f"{root}/matlab_stitch", exist_ok=True)
    V.stitch_volume(fns, coords, tile_idx=tidx, **opts)


@pytest.fixture
def mip_batch(monkeypatch):
    """set(req): mip_zarr's batch size request (rounded to chunks as MATLAB's) for the frame and
    for mip_zarr itself (None: its default)"""
    real = T.mip_zarr_batch_size

    def set_req(req):
        if req is None:
            return

        def fake(in_size, block_size, dtype, *, batch_size=None, mip_slab=False):
            del batch_size
            return real(in_size, block_size, dtype, batch_size=req, mip_slab=mip_slab)

        monkeypatch.setattr(T, "mip_zarr_batch_size", fake)

    return set_req


def _bits(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a)
    return a.view(f"u{a.dtype.itemsize}") if a.dtype.kind == "f" else a


def _reference(root: str, tmp: str, axis) -> str:
    """mip_zarr of a copy of the stitched result (what XR_MIP_zarr gives on it); its MIPs/"""
    os.makedirs(tmp)
    shutil.copytree(f"{root}/matlab_stitch/{NAME}.zarr", f"{tmp}/{NAME}.zarr")
    T.mip_zarr(f"{tmp}/{NAME}.zarr", axis=axis, parse_cluster=False)
    return f"{tmp}/MIPs"


def _mip_files(mips: str) -> set[str]:
    return {f for f in os.listdir(mips) if f.startswith(NAME)} if os.path.isdir(mips) else set()


def _same_files(got: str, want: str) -> None:
    assert _mip_files(got) == _mip_files(want)
    for f in _mip_files(want):
        if f.endswith(".tif"):
            a, b = read_tiff(f"{got}/{f}"), read_tiff(f"{want}/{f}")
        else:
            with open(f"{got}/{f}/.zarray") as fa, open(f"{want}/{f}/.zarray") as fb:
                assert json.load(fa) == json.load(fb), f
            a, b = read_zarr(f"{got}/{f}"), read_zarr(f"{want}/{f}")
        assert a.dtype == b.dtype and a.shape == b.shape, f
        np.testing.assert_array_equal(_bits(a), _bits(b), err_msg=f)


def _numpy_mips(out: np.ndarray) -> dict[str, np.ndarray]:
    """NaN-ignoring maxima in the tiffs' orientation (z: (y, x); y: (x, z); x: (y, z))"""
    m = np.fmax.reduce
    return {"z": m(out, axis=0), "y": m(out, axis=1).T, "x": m(out, axis=2).T}


# ---------------------------------------------------------------------------------------------
# the y and x MIPs during blending equal mip_zarr's of the result
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("cls", ["uint16", "single"])
@pytest.mark.parametrize("layout", sorted(LAYOUTS))
def test_mips_during_blending_equal_mip_zarrs_of_the_result(tmp_path, mip_batch, capsys, layout,
                                                             cls):  # fmt: skip
    mip_batch(LAYOUTS[layout][2])
    root = str(tmp_path / "run")
    os.makedirs(root)
    _stitch(root, cls, layout, mip_axis=(1, 1, 1))
    assert MERGED in capsys.readouterr().out
    got = f"{root}/matlab_stitch/MIPs"
    _same_files(got, _reference(root, str(tmp_path / "ref"), (1, 1, 1)))
    out = read_zarr(f"{root}/matlab_stitch/{NAME}.zarr")
    assert out.shape == SIZE
    for lab, want in _numpy_mips(out).items():
        np.testing.assert_array_equal(read_tiff(f"{got}/{NAME}_MIP_{lab}.tif"), want)
    # the flags are removed, and mip_zarr's
    assert not os.listdir(f"{root}/matlab_stitch/zarr_flags")
    assert not os.path.exists(f"{got}/zarr_flag") or not os.listdir(f"{got}/zarr_flag")


@pytest.mark.parametrize("cls", ["uint16", "single"])
def test_the_slab_mips_take_the_tasks_threads(tmp_path, mip_batch, monkeypatch, cls):
    # (a task's num_threads reaches block_mips, as its z MIP and reads; the same files)
    import functools

    mip_batch(LAYOUTS["across"][2])
    monkeypatch.setattr(
        SB, "process_stitch_block", functools.partial(SB.process_stitch_block, num_threads=3)
    )
    threads = []
    real = T.block_mips

    def spy(*a, **k):
        threads.append(k.get("num_threads"))
        return real(*a, **k)

    monkeypatch.setattr(T, "block_mips", spy)
    root = str(tmp_path / "run")
    os.makedirs(root)
    _stitch(root, cls, "across", mip_axis=(1, 1, 1))
    assert threads and set(threads) == {3}
    _same_files(f"{root}/matlab_stitch/MIPs", _reference(root, str(tmp_path / "ref"), (1, 1, 1)))


def test_the_z_mip_is_the_one_of_the_stitch_without_mip_axis(tmp_path, mip_batch):
    # (the z MIP stays MATLAB's, merged from the flags' z MIPs: the same bits with y and x)
    mip_batch(LAYOUTS["across"][2])
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    os.makedirs(a)
    os.makedirs(b)
    _stitch(a, "single", "across")
    _stitch(b, "single", "across", mip_axis=(1, 1, 1))
    za = read_tiff(f"{a}/matlab_stitch/MIPs/{NAME}_MIP_z.tif")
    zb = read_tiff(f"{b}/matlab_stitch/MIPs/{NAME}_MIP_z.tif")
    np.testing.assert_array_equal(_bits(za), _bits(zb))


@pytest.mark.parametrize(
    "axis, files",
    [
        ((1, 0, 0), {"MIP_z.tif"}),
        ((0, 1, 1), {"MIP_y.tif", "MIP_x.tif", "y.zarr", "x.zarr", "z.zarr"}),
        ((0, 1, 0), {"MIP_y.tif", "y.zarr", "x.zarr", "z.zarr"}),
        ((0, 0, 1), {"MIP_x.tif", "y.zarr", "x.zarr", "z.zarr"}),
        ((1, 1, 1), {"MIP_z.tif", "MIP_y.tif", "MIP_x.tif", "y.zarr", "x.zarr", "z.zarr"}),
        ((0, 0, 0), set()),
    ],
)
def test_mip_axis_gives_the_mips_it_names(tmp_path, monkeypatch, axis, files):
    calls = []
    real = T._mip_zarr

    def spy(*a, **k):
        calls.append(dict(k, mip_path=a[1], fsname=a[2]))
        return real(*a, **k)

    monkeypatch.setattr(T, "_mip_zarr", spy)
    saved = []
    real_flag = SB.save_block_flag

    def flag_spy(*a, **k):
        saved.append(k.get("mip_batch_size"))
        return real_flag(*a, **k)

    monkeypatch.setattr(SB, "save_block_flag", flag_spy)
    root = str(tmp_path)
    _stitch(root, "uint16", "across", blend_method="max", mip_axis=axis)
    got = _mip_files(f"{root}/matlab_stitch/MIPs")
    assert got == {f"{NAME}_{f}" for f in files}
    if any(axis[1:]):
        assert [c["axis"] for c in calls] == [(0, axis[1], axis[2])]
        # (in the z MIP's folder, as an absolute path, and named after the result)
        assert calls[0]["mip_path"] == slash_path(os.path.abspath(f"{root}/matlab_stitch/MIPs/"))
        assert calls[0]["fsname"] == NAME
        assert all(s is not None for s in saved) and saved
    else:
        # (today's z MIP: no mip_zarr, no slab MIPs in the flags)
        assert calls == []
        assert all(s is None for s in saved)
    if axis[0]:
        out = read_zarr(f"{root}/matlab_stitch/{NAME}.zarr")
        np.testing.assert_array_equal(
            read_tiff(f"{root}/matlab_stitch/MIPs/{NAME}_MIP_z.tif"), out.max(axis=0)
        )


def test_without_save_mip_no_mips_are_made(tmp_path, monkeypatch):
    saved = []
    real_flag = SB.save_block_flag

    def flag_spy(*a, **k):
        saved.append(1)
        return real_flag(*a, **k)

    monkeypatch.setattr(SB, "save_block_flag", flag_spy)
    root = str(tmp_path)
    _stitch(root, "uint16", "across", save_mip=False, mip_axis=(1, 1, 1))
    assert not _mip_files(f"{root}/matlab_stitch/MIPs")
    assert saved == []


@pytest.mark.parametrize("cls", ["uint16", "single"])
@pytest.mark.parametrize("axis, merged", [((1, 0, 0), False), ((0, 1, 1), True)])
def test_large_data_mips_read_the_result_unless_mip_axis_asks(
    tmp_path, mip_batch, monkeypatch, capsys, cls, axis, merged
):
    # (MATLAB's large-data path: y, x and z by mip_zarr. By default from the result, as MATLAB;
    # with mip_axis asking for y or x merged from the tasks' flags. The same files as mip_zarr of
    # the result either way, whatever mip_axis says)
    mip_batch(LAYOUTS["across"][2])
    monkeypatch.setattr(SB, "mip_memory", lambda cluster_mode, config_file="": 1e-6)
    root = str(tmp_path / "run")
    os.makedirs(root)
    _stitch(root, cls, "across", mip_axis=axis)
    out = capsys.readouterr().out
    assert (MERGED in out) == merged and NOT_MERGED not in out
    _same_files(f"{root}/matlab_stitch/MIPs", _reference(root, str(tmp_path / "ref"), (1, 1, 1)))


def test_the_default_large_data_path_is_matlabs(tmp_path, mip_batch, monkeypatch):
    # (the default mip_axis on the large-data path, as before mip_axis: empty flags, no MIP batch
    # size in the tasks' records, the flags removed before mip_zarr, which gets no flags and runs
    # its MIP block tasks on the result)
    from petakit5d.jobs import framework

    mip_batch(LAYOUTS["across"][2])
    monkeypatch.setattr(SB, "mip_memory", lambda cluster_mode, config_file="": 1e-6)
    real = framework.run_tasks
    seen = []

    def spy(inputs, outputs, tasks, **kw):
        r = real(inputs, outputs, tasks, **kw)
        func = tasks[0].func if tasks else ""
        sizes = [os.path.getsize(f) for f in outputs if os.path.isfile(f)]
        seen.append((func, [dict(t.kwargs) for t in tasks], sizes))
        return r

    monkeypatch.setattr(framework, "run_tasks", spy)
    calls = []
    real_mip = T.mip_zarr

    def mip_spy(*a, **k):
        calls.append(dict(k, flags_exist=os.path.isdir(f"{root}/matlab_stitch/zarr_flags")
                          and bool(os.listdir(f"{root}/matlab_stitch/zarr_flags"))))  # fmt: skip
        return real_mip(*a, **k)

    monkeypatch.setattr(T, "mip_zarr", mip_spy)
    root = str(tmp_path / "run")
    os.makedirs(root)
    _stitch(root, "uint16", "across")
    blend = [x for x in seen if x[0].endswith(":process_stitch_block")]
    assert blend and all("mip_batch_size" not in kw and not kw["save_mip"] for kw in blend[0][1])
    assert blend[0][2] and set(blend[0][2]) == {0}
    assert len(calls) == 1 and calls[0]["axis"] == (1, 1, 1)
    assert list(calls[0]["block_flag_fullpaths"]) == [] and "result_dir_name" not in calls[0]
    assert not calls[0]["flags_exist"]
    assert any(x[0].endswith(":mip_block") for x in seen)


def test_slab_mips_only_when_their_merge_fits(tmp_path, mip_batch, monkeypatch, capsys):
    # (a merge over the memory of this process: the tasks save no slab MIPs, mip_zarr reads the
    # result; the same files)
    mip_batch(LAYOUTS["across"][2])
    monkeypatch.setattr(V, "_slab_merge_fits", lambda *a: False)
    saved = []
    real_flag = SB.save_block_flag

    def flag_spy(*a, **k):
        saved.append(k.get("mip_batch_size"))
        return real_flag(*a, **k)

    monkeypatch.setattr(SB, "save_block_flag", flag_spy)
    root = str(tmp_path / "run")
    os.makedirs(root)
    _stitch(root, "uint16", "across", mip_axis=(1, 1, 1))
    out = capsys.readouterr().out
    assert "would not fit the memory of the merge" in out
    assert MERGED not in out and NOT_MERGED not in out
    assert saved and all(m is None for m in saved)
    _same_files(f"{root}/matlab_stitch/MIPs", _reference(root, str(tmp_path / "ref"), (1, 1, 1)))


def test_the_merge_fits_half_of_the_memory(monkeypatch):
    # (tools.mip.merge_memory of the result against half of this process's memory, mip_zarr's
    # limit; unknown memory: no limit)
    from petakit5d.core import memory

    size, batch, block = (31, 99, 117), (16, 32, 32), (8, 16, 16)
    need = T.merge_memory(size, batch, block, "uint16")
    for mem, fits in ((2 * need, True), (2 * need * 0.999, False), (float("nan"), True)):
        monkeypatch.setattr(memory, "get_system_memory", lambda m=mem: m)
        assert V._slab_merge_fits(size, batch, block, "uint16") is fits, mem


@pytest.mark.parametrize("axis", [(1, 1, 1), (0, 1, 0)])
def test_a_restitch_replaces_the_y_and_x_mips(tmp_path, mip_batch, capsys, axis):
    # (the result deleted, its MIPs kept, new data stitched into the folder: the MIPs mip_axis
    # asks for are the new result's, as the z MIP is, also where an earlier run left all three)
    mip_batch(LAYOUTS["across"][2])
    root = str(tmp_path / "run")
    os.makedirs(root)
    _stitch(root, "uint16", "across", mip_axis=(1, 1, 1))
    shutil.move(f"{root}/matlab_stitch/MIPs", f"{tmp_path}/kept")
    shutil.rmtree(root)
    os.makedirs(f"{root}/matlab_stitch")
    shutil.move(f"{tmp_path}/kept", f"{root}/matlab_stitch/MIPs")
    gt2 = (_gt("uint16") // 2 + 7).astype(np.uint16)
    capsys.readouterr()
    _stitch(root, "uint16", "across", gt=gt2, mip_axis=axis)
    assert "The output results exist" not in capsys.readouterr().out
    ref = _reference(root, str(tmp_path / "ref"), (1, 1, 1))
    got = f"{root}/matlab_stitch/MIPs"
    for f in _mip_files(ref):
        if f.endswith(".tif") and not any(axis[i] for i, a in enumerate("zyx") if f[-5] == a):
            continue
        read = read_tiff if f.endswith(".tif") else read_zarr
        np.testing.assert_array_equal(read(f"{got}/{f}"), read(f"{ref}/{f}"), err_msg=f)


def test_a_result_path_elsewhere_keeps_the_mips_together(tmp_path, mip_batch):
    # (the y and x MIPs and slabs of mip_axis go to the z MIP's folder, MATLAB's
    # <tiles>/<result folder name>/MIPs, also for a result outside the tiles' folder)
    mip_batch(LAYOUTS["across"][2])
    root = str(tmp_path / "run")
    os.makedirs(root)
    other = tmp_path / "elsewhere" / "stitched"
    other.mkdir(parents=True)
    _stitch(root, "uint16", "across", mip_axis=(1, 1, 1),
            result_path=str(other / f"{NAME}.zarr"))  # fmt: skip
    got = f"{root}/stitched/MIPs"
    assert {f[len(NAME) + 1 :] for f in _mip_files(got)} == {
        "MIP_z.tif", "MIP_y.tif", "MIP_x.tif", "y.zarr", "x.zarr", "z.zarr"
    }  # fmt: skip
    assert not os.path.isdir(other / "MIPs") or not _mip_files(str(other / "MIPs"))
    os.makedirs(f"{tmp_path}/ref")
    shutil.copytree(other / f"{NAME}.zarr", f"{tmp_path}/ref/{NAME}.zarr")
    T.mip_zarr(f"{tmp_path}/ref/{NAME}.zarr", axis=(1, 1, 1), parse_cluster=False)
    _same_files(got, f"{tmp_path}/ref/MIPs")


@pytest.mark.parametrize("factor, merged", [(1.0, True), (0.999, False)])
def test_the_gate_agrees_with_mip_zarrs_limit(tmp_path, mip_batch, monkeypatch, capsys, factor,
                                              merged):  # fmt: skip
    # (the stitch's own gate call, with this process's memory 2 x merge_memory of the result
    # (merged) or just below (refused before blending: no slab MIPs, the result read), for the
    # gate and mip_zarr's merge only; the same files either way)
    import inspect

    from petakit5d.core import memory

    mip_batch(LAYOUTS["across"][2])
    batch, block, _ = LAYOUTS["across"]
    need = T.merge_memory(SIZE, batch, block, "uint16")
    real = memory.get_system_memory

    def fake():
        if {f.function for f in inspect.stack()[1:4]} & {"_slab_merge_fits", "_mip_zarr"}:
            return 2 * need * factor
        return real()

    monkeypatch.setattr(memory, "get_system_memory", fake)
    root = str(tmp_path / "run")
    os.makedirs(root)
    _stitch(root, "uint16", "across", mip_axis=(1, 1, 1))
    out = capsys.readouterr().out
    assert (MERGED in out) == merged and NOT_MERGED not in out
    assert ("would not fit the memory of the merge" in out) == (not merged)
    _same_files(f"{root}/matlab_stitch/MIPs", _reference(root, str(tmp_path / "ref"), (1, 1, 1)))


def test_a_result_path_through_a_symlink_keeps_the_mips_together(tmp_path, mip_batch):
    # (a result_path under a symlinked folder: the y and x MIPs and slabs go to the z MIP's
    # folder, nowhere else)
    mip_batch(LAYOUTS["across"][2])
    root = str(tmp_path / "run")
    os.makedirs(root)
    os.makedirs(tmp_path / "real" / "deep" / "stitched")
    try:
        os.symlink(tmp_path / "real" / "deep", tmp_path / "link")
    except (OSError, NotImplementedError) as e:
        pytest.skip(f"no symlinks here: {e}")
    rp = tmp_path / "link" / "stitched" / f"{NAME}.zarr"
    _stitch(root, "uint16", "across", mip_axis=(1, 1, 1), result_path=str(rp))
    found = {}
    for dp, dn, fns in os.walk(tmp_path, followlinks=False):
        for f in fns + dn:
            mip = "_MIP_" in f or f.endswith(("_y.zarr", "_x.zarr", "_z.zarr"))
            if f.startswith(NAME) and mip:
                found.setdefault(os.path.relpath(dp, tmp_path), set()).add(f[len(NAME) + 1 :])
    assert found == {
        os.path.join("run", "stitched", "MIPs"): {
            "MIP_z.tif", "MIP_y.tif", "MIP_x.tif", "y.zarr", "x.zarr", "z.zarr"
        }
    }  # fmt: skip
    os.makedirs(tmp_path / "ref")
    shutil.copytree(rp, tmp_path / "ref" / f"{NAME}.zarr")
    T.mip_zarr(str(tmp_path / "ref" / f"{NAME}.zarr"), axis=(1, 1, 1), parse_cluster=False)
    _same_files(f"{root}/stitched/MIPs", str(tmp_path / "ref" / "MIPs"))


@pytest.mark.parametrize("large", [False, True])
def test_a_result_path_without_zarr_is_restitched_under_its_name(tmp_path, mip_batch,
                                                                  monkeypatch, large):  # fmt: skip
    # (a result_path without .zarr: the y and x MIPs and slabs are named after the result, as
    # the z MIP is, not after the temporary result, so a second stitch replaces them; also on
    # the large-data path with mip_axis)
    mip_batch(LAYOUTS["across"][2])
    if large:
        monkeypatch.setattr(SB, "mip_memory", lambda cluster_mode, config_file="": 1e-6)
    root = str(tmp_path / "run")
    want = {f"{NAME}_{f}" for f in ("MIP_z.tif", "MIP_y.tif", "MIP_x.tif", "y.zarr", "x.zarr",
                                    "z.zarr")}  # fmt: skip
    gt2 = (_gt("uint16") // 2 + 7).astype(np.uint16)
    for n, gt in enumerate((None, gt2)):
        if n:
            shutil.move(f"{root}/matlab_stitch/MIPs", f"{tmp_path}/kept")
            shutil.rmtree(root)
            os.makedirs(f"{root}/matlab_stitch")
            shutil.move(f"{tmp_path}/kept", f"{root}/matlab_stitch/MIPs")
        os.makedirs(root, exist_ok=True)
        rp = f"{root}/matlab_stitch/{NAME}"
        _stitch(root, "uint16", "across", gt=gt, mip_axis=(1, 1, 1), result_path=rp)
        mips = f"{root}/matlab_stitch/MIPs"
        assert {f for f in os.listdir(mips) if f != "zarr_flag"} == want
        ref = tmp_path / f"ref{n}"
        os.makedirs(ref)
        shutil.copytree(rp, ref / f"{NAME}.zarr")
        T.mip_zarr(str(ref / f"{NAME}.zarr"), axis=(1, 1, 1), parse_cluster=False)
        _same_files(mips, str(ref / "MIPs"))


def test_ties_of_minus_and_plus_zero_along_y_and_x(tmp_path, mip_batch):
    # (lines along y and x of -0 that end in the stitch's +0 pad: the merged MIPs keep the first
    # of equal values as mip_zarr of the result does. Lines of NaN along y or x can't be all NaN
    # in a stitch, whose pad is 0: tools.mip's merge test covers them)
    mip_batch(LAYOUTS["across"][2])
    gt = _gt("single")
    gt[4, :, 20] = -0.0
    gt[6, 10, :] = -0.0
    gt[9, :, 100] = -0.0
    root = str(tmp_path / "run")
    os.makedirs(root)
    _stitch(root, "single", "across", gt=gt, blend_method="none", mip_axis=(1, 1, 1))
    out = read_zarr(f"{root}/matlab_stitch/{NAME}.zarr")
    u = out.view(np.uint32)
    zero = (u == 0) | (u == 0x80000000)
    for ax in (1, 2):
        ties = np.all(zero, axis=ax) & np.any(u == 0x80000000, axis=ax) & np.any(u == 0, axis=ax)
        assert ties.any(), ax
    _same_files(f"{root}/matlab_stitch/MIPs", _reference(root, str(tmp_path / "ref"), (1, 1, 1)))


def test_the_stitch_flags_merge_lines_of_nan_and_ties_along_y_and_x(tmp_path):
    # (the blending flags' slab MIPs, SB.save_block_flag of tools.mip.block_mips per batch,
    # merged by mip_zarr's merge: whole lines of NaN of two payloads and of -0/+0 ties along y and
    # x, which a stitch can't make whole (its pad is 0), keep the first NaN and the first of equal
    # values; batches not aligned to the MIP batches. Against the MIPs of the image as one block)
    shape, batch, mbs = (9, 14, 17), (4, 5, 6), (6, 7, 8)
    rng = CounterRNG(16, "y20_lines")
    a = (rng.uniform(shape) * 10 - 5).astype(np.float32)
    nan_a = np.uint32(0xFFC00000).view(np.float32)
    nan_b = np.uint32(0x7FC00123).view(np.float32)
    a[2, :, 3] = nan_b
    a[2, 1::2, 3] = nan_a
    a[5, 6, :] = nan_a
    a[5, 6, 4:] = nan_b
    a[7, :, 11] = -0.0
    a[7, 9:, 11] = 0.0
    a[1, 12, :] = 0.0
    a[1, 12, 3:9] = -0.0
    flags = []
    for b0 in range(0, shape[0], batch[0]):
        boxes, mips = [], []
        for b1 in range(0, shape[1], batch[1]):
            for b2 in range(0, shape[2], batch[2]):
                lo = (b0, b1, b2)
                hi = tuple(min(lo[q] + batch[q], shape[q]) for q in range(3))
                box = (*lo, *hi)
                blk = a[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]]
                boxes.append(list(box))
                mips.append(T.block_mips(blk, box, mbs, "single"))
        flags.append(str(tmp_path / f"blocks_{b0}.mat"))
        SB.save_block_flag(flags[-1], [b0], [], [], block_boxes=boxes, block_mips=mips,
                           mip_batch_size=mbs)  # fmt: skip
    whole = T.block_mips(a, (0, 0, 0, *shape), mbs, "single")
    for p in range(3):
        slab = T.merge_block_mips(flags, p, shape, mbs, "single")
        assert slab is not None
        np.testing.assert_array_equal(_bits(slab), _bits(whole[p].reshape(slab.shape)))
    u = _bits(whole[1])
    assert np.any(u == 0x7FC00123) and np.any(u == 0xFFC00000) and np.any(u == 0x80000000)


# ---------------------------------------------------------------------------------------------
# resumed runs and cluster mode
# ---------------------------------------------------------------------------------------------


def _interrupt(root: str, keep: int) -> None:
    """the state of a run that stopped during blending: the temporary result back in place, the
    flags of its first ``keep`` tasks, no MIPs"""
    st = f"{root}/matlab_stitch"
    (name,) = [f for f in os.listdir(f"{st}/zarr_flags") if f.startswith(f"{NAME}_u1_")]
    os.replace(f"{st}/{NAME}.zarr", f"{st}/{NAME}.zarr{name.removeprefix(NAME)}")
    shutil.rmtree(f"{st}/MIPs")
    fdir = f"{st}/zarr_flags/{name}"
    flags = [f for f in os.listdir(fdir) if f.endswith(".mat")]
    flags = sorted(flags, key=lambda f: int(f.split("_")[1]))
    assert len(flags) > keep
    for f in flags[keep:]:
        os.remove(f"{fdir}/{f}")


@pytest.mark.parametrize("first_axis, merged", [((1, 1, 1), True), ((1, 0, 0), False)])
def test_a_resumed_run_merges_or_reads_the_result(tmp_path, mip_batch, monkeypatch, capsys,
                                                   first_axis, merged):  # fmt: skip
    # flags of an earlier run with the slabs' MIPs are merged with the new ones; flags without
    # them (an earlier run without y and x) make mip_zarr read the result
    mip_batch(LAYOUTS["across"][2])
    monkeypatch.setattr(V, "blend_task_size", lambda *a, **k: 3)
    root = str(tmp_path / "run")
    os.makedirs(root)
    _stitch(root, "single", "across", mip_axis=first_axis, uuid="u1", debug=True)
    _interrupt(root, keep=2)
    capsys.readouterr()
    _stitch(root, "single", "across", mip_axis=(1, 1, 1), uuid="u1")
    out = capsys.readouterr().out
    # (the two tasks with flags are not run again; the next one is)
    assert "Process blocks_1_3 " not in out and "Process blocks_4_6 " not in out
    assert "Process blocks_7_9 " in out
    assert (MERGED in out) == merged and (NOT_MERGED in out) == (not merged)
    # the flags are removed after the MIPs, merged or not
    assert not os.listdir(f"{root}/matlab_stitch/zarr_flags")
    _same_files(f"{root}/matlab_stitch/MIPs", _reference(root, str(tmp_path / "ref"), (1, 1, 1)))


def test_cluster_tasks_save_the_mips_from_their_job_records(tmp_path, mip_batch, monkeypatch,
                                                             capsys):  # fmt: skip
    # the blending tasks run from their JSON records, as a cluster job runs them
    from petakit5d.jobs import framework
    from petakit5d.jobs.tasks import run_record

    mip_batch(LAYOUTS["across"][2])
    real = framework.run_tasks
    ran = []

    def jobs(inputs, outputs, tasks, **kw):
        recs = [t.record() if hasattr(t, "record") else t for t in tasks]
        if recs and str(recs[0].get("func", "")).endswith(":process_stitch_block"):
            for r in recs:
                r = json.loads(json.dumps(r))
                assert r["kwargs"]["mip_batch_size"] == [24, 48, 48]
                run_record(r)
                ran.append(1)
            return [os.path.exists(o) for o in outputs]
        return real(inputs, outputs, tasks, **kw)

    monkeypatch.setattr(framework, "run_tasks", jobs)
    root = str(tmp_path / "run")
    os.makedirs(root)
    _stitch(root, "uint16", "across", mip_axis=(0, 1, 1))
    assert ran
    assert MERGED in capsys.readouterr().out
    _same_files(f"{root}/matlab_stitch/MIPs", _reference(root, str(tmp_path / "ref"), (0, 1, 1)))


# ---------------------------------------------------------------------------------------------
# the parameter: checks, the MATLAB-name layer, the wrapper
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [(1, 1), (1, 0, 0, 1), (np.nan, 0, 1), ()])
def test_mip_axis_needs_three_flags(tmp_path, bad):
    with pytest.raises(V.StitchVolumeError, match="mip_axis needs 3") as e:
        _stitch(str(tmp_path), "uint16", "across", mip_axis=bad)
    assert e.value.identifier == "petakit5d:stitch:badMipAxis"


def test_mip_axis_is_matlabs_flag_order_in_the_matlab_name_layer():
    # (as XR_MIP_zarr's axis: [y x z] in MATLAB's names, (z, y, x) in Python)
    from petakit5d.stitch.dataset import frame_task

    task = frame_task("XR_stitching_frame_zarr_dev_v1({'/mnt/a/t.tif'},[0,0,0],'mipAxis',[1,0,0])")
    assert [bool(v) for v in task.kwargs["mip_axis"]] == [False, True, False]
    task = frame_task("XR_stitching_frame_zarr_dev_v1({'/mnt/a/t.tif'},[0,0,0])")
    assert "mip_axis" not in task.kwargs


def _frame_spy(calls: list):
    """in place of stitch_volume: notes its keyword arguments and makes the volume's result
    folder (without a result the wrapper waits 0.1 minutes a tile for it and tries again)"""

    def spy(*_a, **kw):
        calls.append(kw)
        os.makedirs(kw["result_path"])

    return spy


@pytest.mark.parametrize(
    "axis, text",
    [((1, 0, 0), None), ((0, 1, 1), "[1,1,0]"), ((1, 0, 1), "[0,1,1]"), ((0, 0, 0), "[0,0,0]")],
)
def test_the_wrapper_passes_mip_axis_to_the_frame(tmp_path, monkeypatch, axis, text):
    from petakit5d.stitch import dataset as SD
    from petakit5d.testing.synth import write_stitch_tiles

    calls, strings = [], []
    monkeypatch.setattr(V, "stitch_volume", _frame_spy(calls))
    real = SD.frame_task
    monkeypatch.setattr(SD, "frame_task", lambda s: strings.append(s) or real(s))
    tiles = cut_tiles(_gt("uint16"), STARTS, TILE, (PX, PX, PX))
    csv = write_stitch_tiles(str(tmp_path), tiles)[1]
    SD.stitch_dataset(str(tmp_path) + "/", csv, dsr=True, resample_type="isotropic",
                      xy_pixel_size=PX, axis_order="x,y,z", xcorr_shift=False,
                      channel_patterns=("CamA_ch0",), primary_ch="CamA_ch0", parse_cluster=False,
                      mip_axis=axis)  # fmt: skip
    assert len(calls) == len(strings) == 1
    if text is None:
        assert "mipAxis" not in strings[0] and "mip_axis" not in calls[0]
    else:
        assert strings[0].endswith(f",'mipAxis',{text})")
        assert tuple(bool(v) for v in calls[0]["mip_axis"]) == tuple(bool(v) for v in axis)


@pytest.mark.parametrize("workers", [1, 2])
def test_the_wrapper_passes_mip_axis_with_local_workers(tmp_path, monkeypatch, workers):
    # (mipAxis and a given localWorkerNum both reach the frame from its string)
    from petakit5d.stitch import dataset as SD
    from petakit5d.testing.synth import write_stitch_tiles

    calls, strings = [], []
    monkeypatch.setattr(V, "stitch_volume", _frame_spy(calls))
    real = SD.frame_task
    monkeypatch.setattr(SD, "frame_task", lambda s: strings.append(s) or real(s))
    tiles = cut_tiles(_gt("uint16"), STARTS, TILE, (PX, PX, PX))
    csv = write_stitch_tiles(str(tmp_path), tiles)[1]
    SD.stitch_dataset(str(tmp_path) + "/", csv, dsr=True, resample_type="isotropic",
                      xy_pixel_size=PX, axis_order="x,y,z", xcorr_shift=False,
                      channel_patterns=("CamA_ch0",), primary_ch="CamA_ch0", parse_cluster=False,
                      mip_axis=(1, 0, 1), local_worker_num=workers)  # fmt: skip
    assert len(calls) == len(strings) == 1
    assert strings[0].endswith(f",'mipAxis',[0,1,1],'localWorkerNum',{workers})")
    assert tuple(bool(v) for v in calls[0]["mip_axis"]) == (True, False, True)
    assert calls[0]["local_worker_num"] == workers
    assert calls[0].get("local_worker_num_tiles", True)


def test_the_wrapper_checks_mip_axis(tmp_path):
    from petakit5d.stitch import dataset as SD

    with pytest.raises(V.StitchVolumeError, match="mip_axis needs 3"):
        SD.stitch_dataset(str(tmp_path) + "/", str(tmp_path / "ImageList.csv"), mip_axis=(1, 1))
