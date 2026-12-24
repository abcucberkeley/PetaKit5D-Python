"""GPU reads and writes near the GPU's capacity (gpu.io, gpu.zarr; ``-m gpu``).

- Three zarr tiles deconvolved by a GPU ``decon_file`` task with zarr results, on a GPU whose
  free memory is only a little above what the decon's own check asks for (a ballast taken
  outside CuPy's pool, R04's method; the points of the stage-1 review's runs): every file stays
  on the GPU (no CPU rerun, no failed task), nothing is kept and no GPU path goes off. Before
  the fix, cpp-zarr's "Not enough GPU memory" sent files 2 and 3 to the CPU decon (B1) and the
  tile's any-nonzero check failed the task (B2).
- The plan's 6.2.5: a 250-plane demo tile as zarr still runs on a 12 GB GPU (Titan V) with GPU
  reads and writes on.
- R2-6: a padded decon of a tile read into GPU memory (OMW and RL, the loop and the half-spectrum
  paths) completes, with the result of the same call without the ballast, at the check's figure
  with the tile counted as held. It takes nearly all of the GPU's free memory for each of four
  calls (it leaves the check's figure plus 80 MiB), so it needs the GPU to itself: another
  process allocating on the GPU meanwhile can make it fail.

Each run is a fresh process (the libraries' kept buffers and CuPy's pool as in a task).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_io_helpers as H  # noqa: E402

from petakit5d import io  # noqa: E402

SHAPE = (128, 1024, 512)

_TRIAL = textwrap.dedent(
    """
    import glob, json, os, sys, warnings
    os.environ["PETAKIT5D_GPU_IO"] = sys.argv[2]
    os.environ.pop("PETAKIT5D_GPU_IO_MIN_BYTES", None)
    import cupy as cp
    from petakit5d.decon import decon_file
    from petakit5d.decon import rl_file as RF, rl_gpu
    from petakit5d.gpu import device, io as gio, zarr as gzarr
    device.select_device()
    work, F = sys.argv[1], int(sys.argv[3])
    log = {"calls": [], "needs": []}
    real_check = rl_gpu._check_memory
    def check(need, cached):
        log["needs"].append(int(need.total))
        return real_check(need, cached)
    rl_gpu._check_memory = check
    real_rl = RF.rl_decon_file
    def rl(*a, **kw):
        log["calls"].append(kw.get("use_gpu"))
        return real_rl(*a, **kw)
    RF.rl_decon_file = rl
    free0, _ = cp.cuda.runtime.memGetInfo()
    ptr = cp.cuda.runtime.malloc(int(free0 - F)) if F else None
    files = sorted(glob.glob(os.path.join(work, "in", "*.zarr")))
    out = os.path.join(work, "out", sys.argv[2] + "_" + str(F))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            decon_file(files, 0.108, 0.3, out, psf_file=os.path.join(work, "psf.tif"), dz_psf=0.3,
                       background=100, rl_method="omw", decon_iter=2, wiener_alpha=0.005,
                       otf_cum_thresh=0.87, skewed=True, edge_erosion=0, parse_cluster=False,
                       gpu_job=True, reverse=True, save_zarr=True, gpu_spectra=sys.argv[4])
    except Exception as e:
        log["error"] = f"{type(e).__name__}: {e}"
    log["lost"] = gio.lost_count()
    log["offs"] = [gzarr._off, gzarr._write_off]
    log["lost_libs"] = sorted(gio._lost_libs)
    if ptr is not None:
        cp.cuda.runtime.free(ptr)
    print("RESULT " + json.dumps(log), flush=True)
    """
)


def _trial(work, mode, F, spectra="full"):
    env = dict(os.environ)
    p = subprocess.run(
        [sys.executable, "-c", _TRIAL, str(work), mode, str(int(F)), spectra],
        capture_output=True,
        text=True,
        timeout=1800,
        env=env,
    )
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
    assert p.returncode == 0 and lines, (p.stderr or p.stdout)[-3000:]
    return json.loads(lines[-1][7:])


def _tiles():
    """three 128 x 1024 x 512 uint16 tiles: crops of the demo tile (the review's) when
    PETAKIT5D_DEMO_DATA has it, else synthetic beads"""
    demo = os.path.join(
        os.environ.get("PETAKIT5D_DEMO_DATA", ""), "PetaKit5D_demo_cell_image_dataset"
    )
    tif = os.path.join(demo, _DEMO_TILE)
    if os.path.isfile(tif):
        import cpptiff

        a = cpptiff.read_tiff(tif, num_threads=4)
        nz, ny, nx = SHAPE
        return [np.ascontiguousarray(a[:nz, y0 : y0 + ny, :nx]) for y0 in (0, 388, 776)]
    tile = np.tile(H.frame(1, (32, 256, 128)), (4, 4, 4))
    return [np.roll(tile, 97 * k, axis=1) for k in range(3)]


_DEMO_TILE = (
    "Scan_Iter_0000_0000_CamA_ch0_CAM1_stack0000_488nm_0000000msec_0106126432msecAbs_000x_000y"
    "_000z_0000t.tif"
)


@pytest.fixture
def gpu(monkeypatch):
    return H.gpu_setup(monkeypatch, H.zarr_usable)


@pytest.mark.gpu
@pytest.mark.parametrize("cls", ["uint16", "float32"])
def test_any_nonzero_makes_no_full_size_temporary(gpu, cls):
    """B2: the tile's any-nonzero check allocates nothing of the tile's size"""
    cp = gpu
    from petakit5d.gpu import io as gio
    from petakit5d.gpu import memory

    a = cp.zeros((64, 512, 512), dtype=cls)
    a[63, 511, 511] = 1
    with memory.track_peak() as p:
        assert gio.any_nonzero(a)
    assert p.peak_above_start < (1 << 20), p.peak_above_start


@pytest.mark.gpu
def test_reads_and_writes_never_run_on_the_decons_stream(gpu, tmp_path, monkeypatch):
    """S1: a read at a file's start and a result's write go on the library's own streams (lost
    work never sits in front of the decon's kernels)"""
    cp = gpu
    import cppzarr

    from petakit5d.gpu import io as gio
    from petakit5d.gpu import zarr as gzarr

    seen = []
    real_read, real_write = cppzarr.read_zarr, cppzarr.write_zarr

    import functools

    @functools.wraps(real_read)
    def read(*a, **kw):
        if kw.get("out") is not None and not isinstance(kw["out"], np.ndarray):
            seen.append(("read", kw.get("stream")))
        return real_read(*a, **kw)

    @functools.wraps(real_write)  # (gpu.zarr's write rule reads write_zarr's signature)
    def write(path, data, *a, **kw):
        if not isinstance(data, np.ndarray):
            seen.append(("write", kw.get("stream")))
        return real_write(path, data, *a, **kw)

    monkeypatch.setattr(cppzarr, "read_zarr", read)
    monkeypatch.setattr(cppzarr, "write_zarr", write)
    (fn,) = H.make(tmp_path, 1, lambda k: H.frame(k, (40, 96, 88)))
    H.rl_decon_file(fn, str(tmp_path / "o" / "t.zarr"), tmp_path, use_gpu=True, save_zarr=True)
    dev = cp.cuda.Device().id
    kinds = dict(seen)
    assert set(kinds) == {"read", "write"}, seen
    assert kinds["read"] is gio._streams[(dev, "cppzarr", "read")]
    assert kinds["write"] is gio._streams[(dev, "cppzarr", "write")]
    cur = cp.cuda.get_current_stream()
    assert all(s.ptr != cur.ptr for _, s in seen)
    assert gzarr._off == "" and gzarr._write_off == ""
    # (the decon's cached OTFs and FFT plans and the pool's blocks go: later tests count them)
    from petakit5d.decon import rl, rl_gpu
    from petakit5d.gpu import memory

    rl.clear_otf_cache()
    rl_gpu.clear_otf_cache()
    memory.release_cached(plans=True)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("spectra", ["full", "half"])
def test_near_capacity_every_file_stays_on_the_gpu(gpu, tmp_path, spectra):
    cp = gpu
    from petakit5d.decon import rl_gpu

    if cp.cuda.Device().mem_info[1] < (24 << 30):
        pytest.skip("needs a GPU of 24 GB or more (the review's points: an A100)")
    tiles = _tiles()
    os.makedirs(tmp_path / "in")
    for k, t in enumerate(tiles):
        io.write_zarr(t, str(tmp_path / "in" / f"t{k}.zarr"), block_size=(256, 256, 256))
    demo_psf = os.path.join(
        os.environ.get("PETAKIT5D_DEMO_DATA", ""), "PetaKit5D_demo_cell_image_dataset", "PSF",
        "488_2_c.tif",
    )  # fmt: skip
    if os.path.isfile(demo_psf):
        import shutil

        shutil.copy(demo_psf, tmp_path / "psf.tif")
    else:
        H.write_tiff(str(tmp_path / "psf.tif"), H.psf())
    cal = _trial(tmp_path, "on", 0, spectra)
    assert "error" not in cal and cal["calls"] == [True] * 3, cal
    need = cal["needs"][0]
    n = int(np.prod(SHAPE))
    # (half spectra, OMW's default: the points start at 3 bytes per voxel, since beside the previous
    # file's result a decon there takes up to 2 bytes per voxel more than its check says)
    # (the review's points and around them: B1 from need + 0.17 GB, B2 at about need + 1.68 GB
    # with the demo tile's crops)
    for x in (1.5, 3, 4, 6, 9, 12, 16, 18, 20, 22, 24, 26, 28, 32):
        if spectra == "half" and x < 3:
            continue
        F = need + rl_gpu._SLACK + x * n
        r = _trial(tmp_path, "on", F, spectra)
        assert "error" not in r, (x, r)
        assert r["calls"] == [True] * 3, (x, r)  # (no CPU rerun)
        assert r["lost"] == 0 and r["offs"] == ["", ""] and r["lost_libs"] == [], (x, r)


_PADDED = textwrap.dedent(
    """
    import hashlib, json, os, sys
    os.environ["PETAKIT5D_GPU_IO"] = "required"
    os.environ["PETAKIT5D_GPU_IO_MIN_BYTES"] = "0"
    import cupy as cp
    from petakit5d.decon import rl_gpu
    from petakit5d.gpu import device, fft, io as gio, memory, zarr as gzarr
    from petakit5d.testing.synth import decon_psf
    device.select_device()
    fn = sys.argv[1]
    pf = decon_psf((21, 41, 41), (3.0, 2.0))
    pb = decon_psf((21, 41, 41), (2.0, 1.4))
    real_check = rl_gpu._check_memory
    st = {}
    def check(need, cached):
        # the GPU's free memory cut to the check's figure with the tile held (a ballast outside
        # CuPy's pool): need, less what is cached and the tile, plus the slack and 16 MiB; the
        # libraries' kept buffers given back first (else the check would give them back)
        cp.cuda.Device().synchronize()
        gio.release()
        st["cached"] = int(cached)
        if st["ballast"]:
            own = rl_gpu._cached_otf_bytes(st["method"]) + fft.cached_plan_bytes()
            b = memory.available_bytes() - (need.total - own - st["tile"]) - rl_gpu._SLACK
            st["ptr"] = cp.cuda.runtime.malloc(b - (16 << 20))
        return real_check(need, cached)
    rl_gpu._check_memory = check
    out = {}
    for method in ("omw", "simplified"):
        for use in (False, True):
            for ballast in (False, True):
                rl_gpu.clear_otf_cache(); fft.clear_plan_cache()
                memory.release_cached(plans=True)
                tile = gzarr.read_tile(fn)
                st.update(ballast=ballast, method=method, tile=int(tile.nbytes))
                key = f"{method} {'mex' if use else 'loop'} {ballast}"
                try:
                    f = rl_gpu.decon_lucy_omw if method == "omw" else rl_gpu.decon_lucy
                    layout = "auto" if method == "omw" else None  # (as a file's decon asks)
                    a = (tile, pf, pb, 2) if method == "omw" else (tile, pf, 2)
                    r = f(*a, background=100.0, use_gpu=True, use_mex=use, edge_erosion=4,
                          fft_padding="mirror", layout=layout)
                    out[key] = hashlib.sha1(cp.asnumpy(r[0]).tobytes()).hexdigest()
                except Exception as e:
                    out[key] = f"error {type(e).__name__}: {e}"
                finally:
                    if "ptr" in st:
                        cp.cuda.runtime.free(st.pop("ptr"))
                    del tile
    print("RESULT " + json.dumps(out), flush=True)
    """
)


@pytest.mark.gpu
@pytest.mark.parametrize("ny", [1032, 1121], ids=["even", "odd"])  # (padded: 1050 and 1125)
def test_padded_gpu_read_batch_fits_the_check_with_the_tile_held(gpu, tmp_path, ny):
    """R2-6: a padded decon of a tile read into GPU memory (OMW and RL, the loop and the
    half-spectrum paths) completes, with the same result, on a GPU whose free memory is cut to
    the check's figure with the tile counted as held (the tile is retired right after the pad);
    with the tile counted as new memory on top (the check before) the check would refuse it. Padded
    to an odd length along y, OMW's half spectra are halved along x (parity row DC4)"""
    cp = gpu
    from petakit5d.decon import padding as FP
    from petakit5d.decon import rl_gpu

    # (y and x not 7-smooth: padded to (96, 1050, 540). The tile, 105 MB, must exceed the slack
    # plus 16 MiB (80 MiB) left over the check's figure: then a check that counted it on top would
    # refuse here, and a call that kept the tile past the pad would run out of memory)
    shape = (96, ny, 530)
    pads = FP.fft_pads(shape, "mirror")
    assert pads is not None
    assert int(np.prod(shape)) * 2 > rl_gpu._SLACK + (16 << 20)
    # (the largest of the four calls' needs, with one spectrum as the plan's work area, and 1 GiB
    # for the CUDA context and the libraries' buffers)
    padded = FP.padded_shape(shape, pads)
    assert padded[1] % 2 == ny % 2
    most = max(
        rl_gpu.memory_need(m, padded, np.uint16, use_mex=u, mask=True).total
        for m in ("omw", "simplified")
        for u in (False, True)
    )
    if cp.cuda.Device().mem_info[0] < most + (1 << 30):
        pytest.skip(f"needs {(most >> 20) + 1024} MiB of free GPU memory")
    fn = str(tmp_path / "a.zarr")
    a = np.tile(H.frame(1, (48, 258, 265)), (2, 5, 2))[:, :ny]
    io.write_zarr(np.ascontiguousarray(a), fn)
    p = subprocess.run(
        [sys.executable, "-c", _PADDED, fn], capture_output=True, text=True, timeout=900
    )
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
    assert p.returncode == 0 and lines, (p.stderr or p.stdout)[-3000:]
    out = json.loads(lines[-1][7:])
    for method in ("omw", "simplified"):
        for path in ("loop", "mex"):
            free, cut = out[f"{method} {path} False"], out[f"{method} {path} True"]
            assert not cut.startswith("error"), (method, path, cut)
            assert cut == free, (method, path)


@pytest.mark.gpu
@pytest.mark.slow
def test_250_planes_of_the_demo_tile_on_a_12_gb_gpu(gpu, tmp_path, monkeypatch):
    """plan 6.2.5: the decon stays on the GPU with GPU reads and writes on (``on``: every result
    written from GPU memory), results equal the switch off's"""
    cp = gpu
    import cpptiff

    total = cp.cuda.Device().mem_info[1]
    if total > (16 << 30):
        pytest.skip("for a GPU of 12-16 GB (a Titan V)")
    demo = os.path.join(
        os.environ.get("PETAKIT5D_DEMO_DATA", ""), "PetaKit5D_demo_cell_image_dataset"
    )
    tif = os.path.join(demo, _DEMO_TILE)
    if not os.path.isfile(tif):
        pytest.skip("PETAKIT5D_DEMO_DATA does not hold the demo tile")
    a = cpptiff.read_tiff(tif, num_threads=4)[:250]
    os.makedirs(tmp_path / "in")
    for k in range(2):
        io.write_zarr(np.ascontiguousarray(np.roll(a, 300 * k, axis=1)),
                      str(tmp_path / "in" / f"t{k}.zarr"), block_size=(256, 256, 256))  # fmt: skip
    import shutil

    shutil.copy(os.path.join(demo, "PSF", "488_2_c.tif"), tmp_path / "psf.tif")
    off = _trial(tmp_path, "off", 0)
    auto = _trial(tmp_path, "on", 0)
    assert "error" not in off and "error" not in auto, (off, auto)
    assert auto["calls"] == [True, True] and auto["lost"] == 0, auto
    for k in range(2):
        x = io.read_zarr(str(tmp_path / "out" / "off_0" / f"t{k}.zarr"))
        y = io.read_zarr(str(tmp_path / "out" / "on_0" / f"t{k}.zarr"))
        assert x.tobytes() == y.tobytes()


# ---------------------------------------------------------------------------------------------
# Z8: the block tasks' threads and memory
# ---------------------------------------------------------------------------------------------


@pytest.mark.gpu
def test_staged_transfers_on_two_threads_keep_their_bytes(gpu):
    """Z8-B1: rl_gpu's downloads (the writer thread's host copy of a result) and uploads (the
    task's thread's batch) share two pinned staging buffers: concurrent transfers of distinct
    data through the real functions keep every byte"""
    cp = gpu
    import threading

    from petakit5d.decon import rl_gpu

    n = 80 << 20  # 160 MiB of uint16: three pieces of the staging buffers
    dev = cp.cuda.Device().id
    hosts = [
        (np.arange(n, dtype=np.uint32) * (2 * k + 3) % 65521).astype(np.uint16) for k in range(2)
    ]
    gpus = [
        cp.asarray((np.arange(n, dtype=np.uint32) * (2 * k + 7) % 65519).astype(np.uint16))
        for k in range(2)
    ]
    want_h = [g.get() for g in gpus]
    want_g = [cp.asarray(h) for h in hosts]
    cp.cuda.Device().synchronize()
    bad = []

    def down():
        cp.cuda.Device(dev).use()
        for k in range(24):
            if not np.array_equal(rl_gpu._to_host(gpus[k % 2]), want_h[k % 2]):
                bad.append(("download", k))

    def up():
        cp.cuda.Device(dev).use()
        for k in range(24):
            if not bool(cp.array_equal(rl_gpu._to_gpu(hosts[k % 2]), want_g[k % 2])):
                bad.append(("upload", k))

    ts = [threading.Thread(target=down), threading.Thread(target=up)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=600)
    assert not any(t.is_alive() for t in ts)
    assert bad == [], bad[:5]


_BLOCK = textwrap.dedent(
    """
    import hashlib, json, os, shutil, sys, warnings
    os.environ["PETAKIT5D_GPU_IO"] = sys.argv[2]
    os.environ.pop("PETAKIT5D_GPU_IO_MIN_BYTES", None)
    import cupy as cp
    import numpy as np
    from petakit5d import io
    from petakit5d.decon import large as L, rl_gpu
    from petakit5d.decon.block import decon_zarr_block
    from petakit5d.gpu import device
    device.select_device()
    work, F = sys.argv[1], int(sys.argv[3])
    needs = []
    real_check = rl_gpu._check_memory
    def check(need, cached):
        needs.append(int(need.total))
        return real_check(need, cached)
    rl_gpu._check_memory = check
    src, psf = os.path.join(work, "big.zarr"), os.path.join(work, "psf.tif")
    out = os.path.join(work, "out", sys.argv[2] + "_" + str(F))
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(os.path.join(out, "flags"))
    shape = tuple(int(v) for v in io.read_zarr(src).shape)
    p = L.border_psf(psf, out, psf_gen=True, deskew=False, skew_angle=-32.45, dz_psf=0.3, dz=0.3,
                     threads=4)
    border = L.border_size(np.shape(p), 0)
    ib, ob = L.in_place_batches(shape, (256, 512, 512), (256, 256, 256), border)
    res = os.path.join(out, "res.zarr")
    io.create_zarr(res, data_size=shape, block_size=(256, 256, 256), dtype="uint16")
    free0, _ = cp.cuda.runtime.memGetInfo()
    ptr = cp.cuda.runtime.malloc(int(free0 - F)) if F else None
    log = {"batches": int(ib.shape[0]), "nvox0": int(np.prod(ib[0, 3:] - ib[0, :3]))}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            done = decon_zarr_block(
                list(range(ib.shape[0])), src, psf, res, os.path.join(out, "flags", "b.mat"),
                ib.tolist(), ob.tolist(), 0.108, 0.3, save_16bit=True, background=100, dz_psf=0.3,
                decon_iter=2, rl_method="omw", wiener_alpha=0.005, otf_cum_thresh=0.87,
                skewed=True, edge_erosion=0, use_gpu=True, psf_gen=True,
                mip_batch_size=(128, 256, 256), gpu_spectra=sys.argv[4])
        log["done"] = list(map(bool, done))
        log["hash"] = hashlib.sha256(io.read_zarr(res).tobytes()).hexdigest()[:16]
    except Exception as e:
        log["error"] = f"{type(e).__name__}: {e}"
    log["need"] = needs[0] if needs else None
    if ptr is not None:
        cp.cuda.runtime.free(ptr)
    shutil.rmtree(out, ignore_errors=True)
    print("RESULT " + json.dumps(log), flush=True)
    """
)


def _block_trial(work, mode, F, spectra="full"):
    p = subprocess.run(
        [sys.executable, "-c", _BLOCK, str(work), mode, str(int(F)), spectra],
        capture_output=True, text=True, timeout=1800, env=dict(os.environ),
    )  # fmt: skip
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
    assert p.returncode == 0 and lines, (p.stderr or p.stdout)[-3000:]
    return json.loads(lines[-1][7:])


def _big_block_data(work):
    """a 512 x 1024 x 512 uint16 volume: two crops of the demo tile stacked (the review's), else
    synthetic beads; the demo PSF or a synthetic one"""
    import shutil

    demo = os.path.join(
        os.environ.get("PETAKIT5D_DEMO_DATA", ""), "PetaKit5D_demo_cell_image_dataset"
    )
    tif = os.path.join(demo, _DEMO_TILE)
    if os.path.isfile(tif):
        import cpptiff

        a = cpptiff.read_tiff(tif, num_threads=4)
        big = np.concatenate([a[:256, :1024, :512], a[244:500, 776:1800, :512]], axis=0)
        shutil.copy(os.path.join(demo, "PSF", "488_2_c.tif"), os.path.join(work, "psf.tif"))
    else:
        big = np.tile(H.frame(2, (64, 256, 128)), (8, 4, 4))
        H.write_tiff(os.path.join(work, "psf.tif"), H.psf())
    io.write_zarr(np.ascontiguousarray(big), os.path.join(work, "big.zarr"),
                  block_size=(256, 256, 256))  # fmt: skip


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("spectra", ["half", "full"])
def test_block_task_near_capacity_completes_with_offs_voxels(gpu, tmp_path, spectra):
    """Z8-B2: a block task (called as a task process calls it, batches 256 x 512 x 512) on a GPU
    whose free memory is a little above the first batch's memory need (the review's points):
    every point completes, with the voxels of the switch off at that point"""
    cp = gpu
    from petakit5d.decon import rl_gpu

    if cp.cuda.Device().mem_info[1] < (24 << 30):
        pytest.skip("needs a GPU of 24 GB or more (the review's points: an A100)")
    _big_block_data(str(tmp_path))
    cal = _block_trial(tmp_path, "on", 0, spectra)
    off0 = _block_trial(tmp_path, "off", 0, spectra)
    assert "error" not in cal and cal["hash"] == off0["hash"], (cal, off0)
    base = cal["need"] + rl_gpu._SLACK
    for x in (2, 4, 6, 8, 10, 12, 14, 16, 24, 32, 48):
        F = base + x * cal["nvox0"]
        off = _block_trial(tmp_path, "off", F, spectra)
        auto = _block_trial(tmp_path, "on", F, spectra)
        assert "error" not in off, (x, off)
        assert "error" not in auto, (x, auto)
        assert all(auto["done"]) and auto["hash"] == off["hash"], (x, auto, off)


@pytest.mark.gpu
def test_block_task_with_host_fallbacks_beside_uploads(gpu, tmp_path, monkeypatch):
    """Z8-B1 in a task: every read-ahead on the CPU (the room check refused) and every GPU write
    refused (the memory check), so the writer's host copies of results run beside the task's
    uploads of the next batches; the result equals the switch off's, three times"""
    cp = gpu
    from petakit5d.decon import block as B
    from petakit5d.decon import large as L
    from petakit5d.gpu import io as gio

    _big_block_data(str(tmp_path))
    src, psf = str(tmp_path / "big.zarr"), str(tmp_path / "psf.tif")
    shape = tuple(int(v) for v in io.read_zarr(src).shape)

    def run(name):
        out = tmp_path / name
        os.makedirs(out / "flags", exist_ok=True)
        p = L.border_psf(psf, str(out), psf_gen=True, deskew=False, skew_angle=-32.45,
                         dz_psf=0.3, dz=0.3, threads=4)  # fmt: skip
        ib, ob = L.in_place_batches(
            shape, (256, 512, 512), (256, 256, 256), L.border_size(np.shape(p), 0)
        )
        res = str(out / "res.zarr")
        io.create_zarr(res, data_size=shape, block_size=(256, 256, 256), dtype="uint16")
        B.decon_zarr_block(
            list(range(ib.shape[0])), src, psf, res, str(out / "flags" / "b.mat"), ib.tolist(),
            ob.tolist(), 0.108, 0.3, save_16bit=True, background=100, dz_psf=0.3, decon_iter=2,
            rl_method="omw", wiener_alpha=0.005, otf_cum_thresh=0.87, skewed=True,
            edge_erosion=0, use_gpu=True, psf_gen=True,
        )  # fmt: skip
        return io.read_zarr(res)

    monkeypatch.setenv("PETAKIT5D_GPU_IO", "off")
    ref = run("off")
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "on")
    monkeypatch.delenv("PETAKIT5D_GPU_IO_MIN_BYTES", raising=False)
    monkeypatch.setattr(B._GPUIO, "room", lambda self, path, box: False)
    monkeypatch.setattr(gio, "_write_fits", lambda lib, nbytes: False)
    hosts = []
    real_host = gio.DeviceResult.host

    def host(self):
        import threading

        hosts.append(threading.current_thread().name)
        return real_host(self)

    monkeypatch.setattr(gio.DeviceResult, "host", host)
    for k in range(3):
        got = run(f"on{k}")
        assert got.tobytes() == ref.tobytes(), k
    assert any(h.startswith("pk5d-decon-write") for h in hosts), hosts
    cp.cuda.Device().synchronize()
