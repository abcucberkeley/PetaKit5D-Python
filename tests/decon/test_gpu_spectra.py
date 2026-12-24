"""The spectra of the GPU decon's FFTs (``gpu_spectra``, ``petakit5d.decon.spectra``; parity row
DC4), without a GPU: the switch and its defaults, where each decon function passes it, what the
in-place block tasks' records hold, and that the CPU's decon does not depend on it. On a GPU:
``tests/gpu/test_gpu_spectra.py``.
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))

import gpu_io_helpers as H  # noqa: E402

from petakit5d import io  # noqa: E402
from petakit5d.decon import file as F0  # noqa: E402
from petakit5d.decon import large as L  # noqa: E402
from petakit5d.decon import rl  # noqa: E402
from petakit5d.decon import rl_file as F  # noqa: E402
from petakit5d.decon import spectra as SP  # noqa: E402

SHAPE = (20, 34, 29)
MODES = [None, "half", "full"]


def test_the_switch_and_its_defaults():
    assert SP.check_gpu_spectra("HALF") == "half" and SP.check_gpu_spectra("full") == "full"
    assert SP.check_gpu_spectra(None) is None
    for bad in ("", "both", 1, True, b"half"):
        with pytest.raises(ValueError) as e:
            SP.check_gpu_spectra(bad)
        assert e.value.identifier == "petakit5d:decon:gpuSpectra"
    # half for OMW, MATLAB's full for the others; a value given wins
    assert SP.HALF_BY_DEFAULT == ("omw",)
    for m in ("omw", "OMW", "simplified", "original", "cudagen"):
        half = m.lower() == "omw"
        assert SP.resolve(None, m) == ("half" if half else "full")
        # a record names a value given, and a default that isn't MATLAB's
        assert SP.named(None, m) == ("half" if half else None) and SP.named("Full", m) == "full"
    for m in ("original", "cudagen", "Original"):
        assert SP.check_gpu_spectra("full", m) == "full"
        for f in (SP.check_gpu_spectra, SP.resolve, SP.named):
            with pytest.raises(ValueError, match="'omw' and 'simplified', not") as e:
                f("half", m)
            assert e.value.identifier == "petakit5d:decon:gpuSpectra"
    for m in ("omw", "simplified"):
        assert SP.resolve("Full", m) == "full" and SP.resolve("half", m) == "half"


@pytest.mark.parametrize(
    ("data", "kw", "want"),
    [
        (np.ones((4, 5, 6), np.uint16), {}, True),
        (np.ones((5, 6), np.float32), {}, True),
        (np.ones((4, 5, 6), np.uint16), {"v": "full"}, False),
        (np.ones((4, 5, 6), np.uint16), {"v": None}, True),
        (np.ones((4, 5, 6), np.uint16), {"v": None, "method": "simplified"}, False),
        (np.ones((4, 5, 6), np.float64), {"v": None}, False),
        (np.ones((4, 5, 6), np.uint16), {"v": None, "background": np.ones((4, 5, 6))}, False),
        (np.ones((4, 5, 6), np.uint16), {"method": "original"}, False),
        (np.ones((4, 5, 6), np.float64), {}, False),
        (np.ones((4, 5, 6), np.uint16), {"debug": True}, False),
        (np.ones((4, 5, 6), np.uint16), {"background": np.ones((4, 5, 6))}, False),
        (np.ones((4, 1, 6), np.uint16), {}, False),
        (np.ones((4, 5, 1), np.uint16), {}, False),
    ],
)
def test_half_spectra_only_where_the_kernels_take_the_call(data, kw, want):
    kw = {"v": "half", "method": "omw", "debug": False, "background": 100, **kw}
    assert SP.half_on_gpu(kw["v"], kw["method"], data, kw["debug"], kw["background"]) is want


@pytest.fixture
def spy(monkeypatch):
    """(use_mex, use_gpu) of each decon call, which runs on the CPU"""
    seen = []
    for name in ("decon_lucy", "decon_lucy_omw"):
        real = getattr(rl, name)

        def wrapped(*a, _real=real, **k):
            seen.append((k.get("use_mex"), k.get("use_gpu")))
            return _real(*a, **{**k, "use_gpu": False})

        wrapped.__pk5d_spec__ = real.__pk5d_spec__
        monkeypatch.setattr(rl, name, wrapped)
    H.hide_gpu(monkeypatch)
    return seen


def _files(tmp_path, zarr):
    (fn,) = H.make(tmp_path, 1, lambda k: H.frame(k, SHAPE), ext=".zarr" if zarr else ".tif",
                   block=(16, 16, 16))  # fmt: skip
    return fn, str(tmp_path / "psf" / "psf.tif")


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("method", ["omw", "simplified"])
@pytest.mark.parametrize("use_gpu", [None, True, False])
def test_rl_decon_file_runs_the_mode_or_the_methods_default(spy, tmp_path, mode, method, use_gpu):
    fn, psf = _files(tmp_path, False)
    F.rl_decon_file(fn, str(tmp_path / "o" / "a.tif"), psf, H.XY, H.DZ, H.DZ, decon_iter=2,
                    rl_method=method, background=H.BG, use_gpu=use_gpu,
                    gpu_spectra=mode)  # fmt: skip
    # (never use_mex=False, which would turn the CPU's own half-spectrum kernels off)
    half = (mode or ("half" if method == "omw" else "full")) == "half"
    assert spy == [(True if half and use_gpu is not False else None, use_gpu)]


_IN_PLACE = {"large_method": "inplace", "save_zarr": True}


@pytest.mark.parametrize(
    ("large", "method", "gpu", "mode", "want"),
    [
        # half spectra by default for OMW only; on the CPU always its own kernels
        ("inplace", "omw", True, None, True),
        ("inplace", "omw", True, "half", True),
        ("inplace", "omw", True, "full", None),
        ("inplace", "simplified", True, None, None),
        ("inplace", "simplified", True, "half", True),
        ("inplace", "omw", False, None, None),
        ("inplace", "omw", False, "half", None),
        ("inmemory", "omw", True, None, True),
        ("inmemory", "omw", True, "half", True),
        ("inmemory", "omw", True, "full", None),
        ("inmemory", "simplified", True, None, None),
        (None, "omw", True, "full", None),
        (None, "simplified", True, None, None),
        (None, "omw", True, None, True),
        (None, "omw", True, "half", True),
    ],
)
def test_decon_file_passes_it_on(spy, tmp_path, monkeypatch, large, method, gpu, mode, want):
    fn, _ = _files(tmp_path, large == "inplace")
    kw = {} if large is None else {
        "large_file": True, "large_method": large, "batch_size": (16, 24, 24),
        "block_size": (16, 16, 16), "save_zarr": large == "inplace",
    }  # fmt: skip
    kw |= {} if mode is None else {"gpu_spectra": mode}
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "off")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        H.decon_file([fn], str(tmp_path / "out"), str(tmp_path), gpu_job=gpu, rl_method=method,
                     decon_iter=2, edge_erosion=0, **kw)  # fmt: skip
    assert spy and {s[0] for s in spy} == {want}


def _in_place_tasks(monkeypatch, tmp_path, **kw):
    from petakit5d.jobs import framework

    tasks = []

    def fake(inputs, outputs, ts, **k):
        tasks.extend(ts)
        return [False] * len(list(outputs))

    monkeypatch.setattr(framework, "run_tasks", fake)
    fn, psf = _files(tmp_path, True)
    with pytest.raises(L.DeconLargeError):
        L.decon_large_in_place(fn, H.XY, H.DZ, str(tmp_path / "d"), psf, dz_psf=H.DZ,
                               batch_size=(16, 24, 24), block_size=(16, 16, 16),
                               parse_cluster=False, **kw)  # fmt: skip
    assert tasks
    return [t.record()["kwargs"] for t in tasks]


def test_the_gpu_block_tasks_records_say_what_they_run(monkeypatch, tmp_path):
    """the in-place controller resolves the default, so that a task's record (call.json) does not
    depend on the version that runs it; a CPU task's record is as before"""
    for i, (kw, want) in enumerate(
        [
            ({"gpu_job": True}, "half"),
            ({"gpu_job": True, "gpu_spectra": "full"}, "full"),
            ({"gpu_job": True, "rl_method": "simplified"}, "full"),
            ({"gpu_job": True, "rl_method": "simplified", "gpu_spectra": "half"}, "half"),
            ({}, None),
        ]
    ):
        for r in _in_place_tasks(monkeypatch, tmp_path / str(i), **kw):
            assert r.get("gpu_spectra") == want and ("gpu_spectra" in r) == (want is not None)


def test_the_id_of_a_files_blocks_holds_what_they_run(monkeypatch, tmp_path):
    """blocks of the two ways never meet in one file: the id of a call (J7) holds the resolved
    value, so a default that changed between two versions makes another id; on the CPU the option
    changes nothing, the id neither"""
    from petakit5d.jobs import framework, resume

    fn, psf = _files(tmp_path, True)
    monkeypatch.setattr(framework, "run_tasks", lambda i, outputs, t, **k: [False] * len(outputs))
    made = []
    real = resume.Resumable.start
    monkeypatch.setattr(
        resume.Resumable, "start", lambda self, *a: made.append(self) or real(self, *a)
    )

    def call(**kw):
        with pytest.raises(L.DeconLargeError):
            L.decon_large_in_place(fn, H.XY, H.DZ, str(tmp_path / "d"), psf, dz_psf=H.DZ,
                                   batch_size=(16, 24, 24), block_size=(16, 16, 16), uuid="u",
                                   parse_cluster=False, **kw)  # fmt: skip
        return made[-1].id, made[-1].settings["parameters"]["gpu_spectra"]

    (a, va), (b, vb), (c, vc) = (call(gpu_job=True, gpu_spectra=v) for v in (None, "HALF", "full"))
    assert (va, vb, vc) == ("half", "half", "full") and a == b != c
    # (the default as it was: full spectra)
    with monkeypatch.context() as m:
        m.setattr(SP, "HALF_BY_DEFAULT", ())
        assert call(gpu_job=True) == (c, "full")
    cpu = [call(gpu_spectra=v) for v in MODES]
    assert {v for _, v in cpu} == {None} and len({i for i, _ in cpu}) == 1 and cpu[0][0] != a


def test_the_read_aheads_room_is_that_of_the_spectra_that_run(monkeypatch, tmp_path):
    """26 bytes per voxel only where the half-spectrum kernels take the file"""
    asked = []
    monkeypatch.setattr(F0, "gpu_has_room", lambda *a: asked.append(a[3]) and False)
    monkeypatch.setattr(F, "rl_decon_file", lambda *a, **k: None)
    monkeypatch.setattr("petakit5d.decon.decon_large_in_memory", lambda *a, **k: None)
    data = H.frame(0, SHAPE)
    fns = {}
    for t in ("uint16", "single", "double"):
        fns[t] = [str(tmp_path / f"{t}{k}.zarr") for k in range(2)]
        for f in fns[t]:
            io.write_zarr(data.astype({"single": np.float32, "double": np.float64}.get(t, t)), f)
    _, psf = _files(tmp_path, False)
    for t, kw, want in (
        ("uint16", {}, "half"),
        ("single", {}, "half"),
        ("double", {}, "full"),
        ("uint16", {"debug": True}, "full"),
        ("uint16", {"background": np.ones(SHAPE)}, "full"),
        ("uint16", {"gpu_spectra": "full"}, "full"),
        ("uint16", {"rl_method": "simplified"}, "full"),
        ("uint16", {"rl_method": "simplified", "gpu_spectra": "half"}, "half"),
    ):
        asked.clear()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            F0.decon_file(fns[t], H.XY, H.DZ, str(tmp_path / "o"), psf_file=psf, dz_psf=H.DZ,
                          save_zarr=True, gpu_job=True, parse_cluster=False, **kw)  # fmt: skip
        assert asked == [want], (t, kw)


def test_a_block_task_recorded_without_the_option_runs_on_full_spectra(spy, monkeypatch, tmp_path):
    """a job of a run started before the option (its call.json has none) finishes its file as
    the file's other jobs did"""
    from petakit5d.decon.block import decon_zarr_block

    fn, psf = _files(tmp_path, True)
    monkeypatch.setenv("PETAKIT5D_GPU_IO", "off")
    for mode, want in ((None, None), ("half", True)):
        spy.clear()
        d = tmp_path / str(mode)
        os.makedirs(d)
        io.create_zarr(str(d / "r.zarr"), data_size=SHAPE, block_size=(16, 16, 16), dtype="uint16")
        box = [[0, 0, 0, *SHAPE]]
        kw = {} if mode is None else {"gpu_spectra": mode}
        assert decon_zarr_block([0], fn, psf, str(d / "r.zarr"), str(d / "f.mat"), box, box, H.XY,
                                H.DZ, background=H.BG, dz_psf=H.DZ, use_gpu=True, **kw)  # fmt: skip
        assert spy == [(want, True)]


@pytest.mark.parametrize("gpu", [False, True])
@pytest.mark.parametrize("method", ["omw", "simplified"])
@pytest.mark.parametrize("mode", MODES)
def test_the_datasets_function_strings_carry_the_switch(spy, tmp_path, monkeypatch, mode, method,
                                                        gpu):  # fmt: skip
    from petakit5d.decon import dataset as D

    fn, psf = _files(tmp_path, False)
    seen = []
    real = D._Loop._func_str
    monkeypatch.setattr(
        D._Loop, "_func_str", lambda self, *a, **k: seen.append(real(self, *a, **k)) or seen[-1]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        D.decon_dataset([os.path.dirname(fn) + "/"], channel_patterns=["tile"], psf_fullpaths=[psf],
                        dz=H.DZ, dz_psf=H.DZ, parse_cluster=False, gpu_spectra=mode, gpu_job=gpu,
                        rl_method=method)  # fmt: skip
    # a value given is named, and for a GPU job a default that isn't MATLAB's
    want = mode or ("half" if gpu and method == "omw" else None)
    assert seen
    for s in seen:
        text = f",'gpuSpectra','{want}'" if want else ""
        assert s.endswith(text + ")") and s.count("'gpuSpectra'") == bool(want)
        assert D.frame_task(s).kwargs.get("gpu_spectra") == want
    with open(os.path.dirname(fn) + "/matlab_decon/parameters.json") as f:
        # (where it isn't MATLAB's way; on the CPU the option does nothing)
        half = gpu and (mode or ("half" if method == "omw" else "full")) == "half"
        assert json.load(f).get("gpuSpectra") == ("half" if half else None)


@pytest.mark.parametrize(
    ("method", "shape", "want"),
    [
        ("omw", (48, 45, 36), "native"),
        ("omw", (47, 45, 36), "native"),  # (z does not count)
        ("omw", (45, 36), "native"),
        ("omw", (48, 44, 36), "matlab"),
        ("omw", (48, 44, 35), "matlab"),
        ("omw", (48, 45, 35), "matlab"),
        ("omw", (45, 35), "matlab"),
        ("simplified", (48, 45, 36), "matlab"),
    ],
)
def test_the_layout_by_the_size(method, shape, want):
    """half spectra along x where OMW's FFTs have an odd length along y and an even one along x"""
    assert SP.layout_by_size(method, shape) == want
    assert SP.halved(method, shape) == shape[-1 if want == "native" else -2]


def test_only_a_files_decon_chooses_by_the_size():
    assert SP.default_layout() == "matlab"
    with pytest.raises(KeyError), SP.by_size():
        assert SP.default_layout() == "auto"
        raise KeyError
    assert SP.default_layout() == "matlab"


@pytest.mark.parametrize("kw", [{}, {"edge_fill": "mean"}, {"rl_method": "simplified"}])
def test_a_decon_made_in_the_overlap_function_keeps_its_own_layout(tmp_path, monkeypatch, kw):
    """the caller's function runs inside the file's decon, but its calls are direct ones"""
    fn, psf = _files(tmp_path, False)
    around = []
    real = rl.decon_lucy_omw

    def omw(*a, **k):
        around.append(SP.default_layout())
        r = real(*a, **k)
        around.append(SP.default_layout())
        return r

    omw.__pk5d_spec__ = real.__pk5d_spec__
    monkeypatch.setattr(rl, "decon_lucy_omw", omw)
    r = F.rl_decon_file(fn, str(tmp_path / "o" / "a.tif"), psf, H.XY, H.DZ, H.DZ, decon_iter=2,
                        background=H.BG, use_gpu=False, overlap_fcn=SP.default_layout,
                        **kw)  # fmt: skip
    assert r.overlap_out == "matlab" and SP.default_layout() == "matlab"
    assert around == ([] if "rl_method" in kw else ["auto", "auto"])


def test_an_error_of_the_overlap_function_leaves_no_layout_behind(tmp_path):
    fn, psf = _files(tmp_path, False)

    def fail():
        raise KeyError(SP.default_layout())

    with pytest.raises(KeyError, match="matlab"):
        F.rl_decon_file(fn, str(tmp_path / "o" / "a.tif"), psf, H.XY, H.DZ, H.DZ, decon_iter=2,
                        background=H.BG, use_gpu=False, overlap_fcn=fail)  # fmt: skip
    assert SP.default_layout() == "matlab"


def test_the_cpu_decon_does_not_depend_on_the_switch(tmp_path):
    from petakit5d import io

    fn, psf = _files(tmp_path, True)
    got = []
    for mode in MODES:
        out = tmp_path / f"o_{mode}"
        H.decon_file([fn], str(out), str(tmp_path), gpu_job=False, rl_method="omw", decon_iter=2,
                     large_file=True, batch_size=(16, 24, 24), block_size=(16, 16, 16),
                     gpu_spectra=mode, **_IN_PLACE)  # fmt: skip
        got.append(io.read_zarr(str(out / os.path.basename(fn))))
    assert got[0].any() and all(g.tobytes() == got[0].tobytes() for g in got[1:])
