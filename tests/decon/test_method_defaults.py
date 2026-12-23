"""The deconvolution's default method and iterations (petakit5d.decon.defaults; parity row DC3).

The port's decon functions default to OMW where MATLAB's wrappers default to RL 'simplified', and
the iterations default by the method: 2 for OMW, 15 for the others; a value given always wins.
The tests check the resolution, each entry point's declared defaults, that a call that leaves
them out equals an explicit 'omw' call with 2 iterations bit for bit (the snake_case API, the
MATLAB-name layer, ``pk5d`` and ``pk5d-master``), and that what the wrappers pass on (the dataset's
function strings, the in-place block tasks, the Slurm jobs' task records, parameters.json) carries
the resolved values.
"""

from __future__ import annotations

import io
import json
import math
import os
import warnings

import numpy as np
import pytest

from petakit5d.decon import defaults as DF
from petakit5d.decon import rl
from petakit5d.jobs import config, single
from petakit5d.jobs import files as jfiles
from petakit5d.testing import slurm_fake
from petakit5d.testing.slurm_fake import SLURM_JOB_VARIABLES, hide_slurm
from petakit5d.testing.synth import CounterRNG, beads, decon_psf

fake_slurm = slurm_fake.fake_slurm  # (the fixture)
POSIX = pytest.mark.skipif(os.name == "nt", reason="The fake Slurm needs a POSIX shell.")

NAME = (
    "Scan_Iter_0000_0000_CamA_ch0_CAM1_stack0000_488nm_0000000msec_0000000000msecAbs_"
    "000x_000y_000z_0000t"
)
SHAPE = (20, 34, 29)  # (z, y, x): 17 and 29 have prime factors above 13 (DC2 pads them)


@pytest.fixture(autouse=True)
def fresh_session(tmp_path_factory, monkeypatch):
    """Slurm hidden unless a test asks for the fake; a new session of single jobs"""
    hide_slurm(monkeypatch, tmp_path_factory.mktemp("no_slurm"))
    for name in (*SLURM_JOB_VARIABLES, "SLURM_CPUS_PER_TASK", "PETAKIT5D_RUNNER_STATE"):
        monkeypatch.delenv(name, raising=False)
    single.reset()
    config.clear_cache()
    rl.clear_otf_cache()
    yield
    single.reset()
    config.clear_cache()


# ---------------------------------------------------------------------------------------------
# the resolution
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "iters", "want"),
    [
        (None, None, ("omw", 2)),
        ("omw", None, ("omw", 2)),
        ("OMW", None, ("OMW", 2)),  # (the method as given; its iterations in any case)
        ("simplified", None, ("simplified", 15)),
        ("Simplified", None, ("Simplified", 15)),
        ("original", None, ("original", 15)),
        ("cudagen", None, ("cudagen", 15)),
        ("omw", 15, ("omw", 15)),
        ("simplified", 2, ("simplified", 2)),
        (None, 7, ("omw", 7)),
        ("omw", 0, ("omw", 0)),  # (0 is a value given)
        ("omw", (), ("omw", 2)),  # (MATLAB's [] is not given)
        ("simplified", np.array([]), ("simplified", 15)),
        ("omw", np.zeros((1, 0)), ("omw", 2)),  # (an empty of any shape, MATLAB's isempty)
        ("simplified", np.zeros((0, 1)), ("simplified", 15)),
    ],
)
def test_the_iterations_resolve_from_the_method(method, iters, want):
    got = DF.resolve(method, iters)
    assert got[0] == want[0] and type(got[0]) is str
    assert got[1] == want[1]


def test_a_value_per_dataset_and_numpy_values_are_kept():
    m, it = DF.resolve(None, (3, 5))
    assert (m, it) == ("omw", (3, 5))
    a = np.array([4.0, 6.0])
    assert DF.resolve("omw", a)[1] is a
    assert DF.resolve("simplified", np.float64(4))[1] == 4


def test_the_defaults_are_the_users_decision():
    assert DF.DEFAULT_METHOD == "omw"
    assert DF.default_iterations("omw") == DF.default_iterations("OMW") == 2
    for m in ("simplified", "original", "cudagen", "anything"):
        assert DF.default_iterations(m) == DF.MATLAB_ITERATIONS == 15


# ---------------------------------------------------------------------------------------------
# the entry points' declarations
# ---------------------------------------------------------------------------------------------

ENTRY_POINTS = [
    ("XR_decon_data_wrapper", "deconIter"),
    ("XR_RLdeconFrame3D", "DeconIter"),
    ("RLdecon_large_in_memory", "DeconIter"),
    ("RLdecon_large_in_place", "DeconIter"),
    ("RLdecon_for_zarr_block", "DeconIter"),
    ("RLdecon", "DeconIter"),
]


@pytest.mark.parametrize(("name", "iter_name"), ENTRY_POINTS)
def test_each_entry_point_declares_the_defaults(name, iter_name):
    import inspect

    from petakit5d.params import find

    spec = find(name)
    by = {p.matlab: p for p in spec.params}
    it, m = by[iter_name], by["RLMethod"]
    assert it.default is None and it.matlab_default == "15" and it.differs
    assert m.default == "omw"
    if name == "RLdecon":  # (MATLAB's RLdecon defaults to 'omw' already)
        assert m.matlab_default is None and not m.differs
    else:
        assert m.matlab_default == "'simplified'" and m.differs
    sig = inspect.signature(spec.func).parameters
    assert sig["decon_iter"].default is None and sig["rl_method"].default == "omw"
    # the table shows MATLAB's default beside the port's
    assert it.default_text() == "15"


def test_pk5d_doc_shows_the_defaults():
    from petakit5d.cli.main import main

    out = io.StringIO()
    assert main(["doc", "decon_dataset"], stdout=out) == 0
    text = out.getvalue()
    assert '--rl-method  (default "omw"; MATLAB RLMethod; differs from MATLAB: ' in text
    assert "--decon-iter  (default null; MATLAB deconIter; differs from MATLAB: " in text


# ---------------------------------------------------------------------------------------------
# a default call equals an explicit 'omw' call with 2 iterations
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def calls(monkeypatch):
    """(method, iterations) of each decon kernel call (CPU)"""
    seen: list[tuple[str, float]] = []
    for name, method, at in (("lucy", "simplified", 2), ("lucy_omw", "omw", 3)):
        real = getattr(rl, name)

        def wrapped(*a, _real=real, _m=method, _at=at, **k):
            seen.append((_m, float(np.asarray(a[_at]).reshape(-1)[0])))
            return _real(*a, **k)

        monkeypatch.setattr(rl, name, wrapped)
    return seen


@pytest.fixture
def passed(monkeypatch):
    """(rl_method, decon_iter) each caller passes to rl_decon_file: the resolved values, never
    None (a task never relies on its own default)"""
    import functools

    from petakit5d.decon import rl_file

    seen: list[tuple] = []
    real = rl_file.rl_decon_file

    @functools.wraps(real)
    def wrapped(*a, **k):
        seen.append((k.get("rl_method"), k.get("decon_iter")))
        return real(*a, **k)

    monkeypatch.setattr(rl_file, "rl_decon_file", wrapped)
    return seen


def _passed_omw_2(seen) -> bool:
    return bool(seen) and all(m == "omw" and float(np.asarray(n)) == 2 for m, n in seen)


def _data(seed=5):
    rng = CounterRNG(seed, "dc3")
    n = max(3, round(math.prod(SHAPE) / 3000))
    pos = rng.uniform((n, 3)) * (np.array(SHAPE, np.float64) - 1)
    im = beads(SHAPE, pos, (2.0, 1.5), 1000.0, 100.0)
    im = im + np.float32(5) * rng.uniform(SHAPE, np.float32)
    return np.floor(im + np.float32(0.5)).astype(np.uint16)


def _files(tmp_path, zarr=False):
    from petakit5d.testing.synth import write_tiff, write_zarr

    d = tmp_path / "data"
    d.mkdir()
    fn = str(d / (NAME + (".zarr" if zarr else ".tif")))
    if zarr:
        write_zarr(fn, _data(), (16, 16, 16), "matlab")
    else:
        write_tiff(fn, _data())
    psf = str(tmp_path / "PSF.tif")
    write_tiff(psf, decon_psf((21, 15, 15), (2.0, 1.5)).astype(np.float32))
    return str(d) + "/", fn, psf


def _read(p):
    from petakit5d.io import read_tiff, read_zarr

    p = str(p)
    return read_zarr(p) if p.rstrip("/").endswith(".zarr") else read_tiff(p)


def same_bits(a, b) -> None:
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape, (a.dtype, a.shape, b.dtype, b.shape)
    assert np.array_equal(
        np.ascontiguousarray(a).view(np.uint8), np.ascontiguousarray(b).view(np.uint8)
    )


EXPLICIT = {"rl_method": "omw", "decon_iter": 2}


def test_rl_decon_file_runs_omw_with_2_iterations(calls, tmp_path):
    from petakit5d.decon.rl_file import rl_decon_file

    d, fn, psf = _files(tmp_path)
    out = {}
    for arm, kw in (("default", {}), ("explicit", EXPLICIT), ("given15", {"decon_iter": 15})):
        rl.clear_otf_cache()
        out[arm] = d + f"{arm}/{NAME}.tif"
        rl_decon_file(
            fn, out[arm], psf, 0.108, 0.3, 0.3, psf_gen=False, use_gpu=False, background=100, **kw
        )
    assert calls == [("omw", 2.0), ("omw", 2.0), ("omw", 15.0)]
    same_bits(_read(out["default"]), _read(out["explicit"]))


@pytest.mark.parametrize("large", [None, "inmemory", "inplace"])
def test_decon_file_runs_omw_with_2_iterations(calls, passed, tmp_path, large):
    from petakit5d.decon.file import decon_file

    d, fn, psf = _files(tmp_path, zarr=large == "inplace")
    kw = {}
    if large is not None:
        kw.update(
            large_file=True,
            large_method=large,
            batch_size=(16, 24, 24),
            block_size=(16, 16, 16),
            save_zarr=large == "inplace",
        )
    ext = ".zarr" if large == "inplace" else ".tif"
    res = {}
    for arm, given in (("default", {}), ("explicit", EXPLICIT)):
        calls.clear()
        rl.clear_otf_cache()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            decon_file(
                fn, 0.108, 0.3, d + arm, psf_file=psf, dz_psf=0.3, edge_erosion=0,
                parse_cluster=False, gpu_job=False, **kw, **given,
            )  # fmt: skip
        assert calls and set(calls) == {("omw", 2.0)}
        assert large == "inplace" or _passed_omw_2(passed), passed
        passed.clear()
        res[arm] = _read(d + f"{arm}/{NAME}{ext}")
        # (the generated PSF is named with the method that ran)
        assert os.path.isfile(d + f"{arm}/psfgen/PSF_omw.tif") or large is not None
    same_bits(res["default"], res["explicit"])


def test_decon_file_keeps_a_method_given_and_its_iterations(calls, tmp_path):
    from petakit5d.decon.file import decon_file

    d, fn, psf = _files(tmp_path)
    for arm, kw, want in (
        ("s", {"rl_method": "simplified"}, ("simplified", 15.0)),
        ("s3", {"rl_method": "simplified", "decon_iter": 3}, ("simplified", 3.0)),
        ("o15", {"rl_method": "omw", "decon_iter": 15}, ("omw", 15.0)),
        ("o4", {"decon_iter": 4}, ("omw", 4.0)),
    ):
        calls.clear()
        decon_file(
            fn, 0.108, 0.3, d + arm, psf_file=psf, dz_psf=0.3, edge_erosion=0,
            parse_cluster=False, gpu_job=False, **kw,
        )  # fmt: skip
        assert calls == [want], arm


def test_decon_large_in_memory_runs_omw_with_2_iterations(calls, passed, tmp_path):
    from petakit5d.decon import large as L

    d, fn, psf = _files(tmp_path)
    res = {}
    for arm, given in (("default", {}), ("explicit", EXPLICIT)):
        calls.clear()
        rl.clear_otf_cache()
        L.decon_large_in_memory(
            fn, psf, d + f"{arm}/{NAME}.tif", 0.108, 0.3, background=100, dz_psf=0.3,
            edge_erosion=0, batch_size=(16, 24, 24), use_gpu=False, psf_gen=False, **given,
        )  # fmt: skip
        assert calls and set(calls) == {("omw", 2.0)}
        assert _passed_omw_2(passed), passed
        passed.clear()
        res[arm] = _read(d + f"{arm}/{NAME}.tif")
    same_bits(res["default"], res["explicit"])


def test_the_in_place_block_tasks_carry_the_resolved_values(calls, passed, tmp_path, monkeypatch):
    """the controller's tasks (call.json on a cluster: the Task records) name 'omw' and 2; the
    block task itself, called without them, runs the same, bit for bit"""
    from petakit5d.decon import large as L
    from petakit5d.jobs import framework
    from petakit5d.jobs.tasks import run_record

    d, fn, psf = _files(tmp_path, zarr=True)
    records = []

    def run_here(inputs, outputs, ts, strip=False, **kw):
        done = []
        for t in ts:
            r = t.record()
            records.append(json.loads(json.dumps(r["kwargs"], default=str)))
            if strip:
                r["kwargs"] = {
                    k: v for k, v in r["kwargs"].items() if k not in ("rl_method", "decon_iter")
                }
            run_record(r)
            done.append(True)
        return done

    res = {}
    for arm, given, strip in (
        ("default", {}, False),
        ("explicit", EXPLICIT, False),
        ("block_default", EXPLICIT, True),  # (the block task's own default)
    ):
        records.clear()
        calls.clear()
        rl.clear_otf_cache()
        monkeypatch.setattr(
            framework, "run_tasks", lambda i, o, ts, _s=strip, **kw: run_here(i, o, ts, _s, **kw)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            L.decon_large_in_place(
                fn, 0.108, 0.3, d + arm, psf, dz_psf=0.3, batch_size=(16, 24, 24),
                block_size=(16, 16, 16), parse_cluster=False, **given,
            )  # fmt: skip
        assert records and all(
            r["rl_method"] == "omw" and float(r["decon_iter"]) == 2 for r in records
        ), records
        assert calls and set(calls) == {("omw", 2.0)}
        assert _passed_omw_2(passed), passed
        passed.clear()
        res[arm] = _read(d + f"{arm}/{NAME}.zarr")
    same_bits(res["default"], res["explicit"])
    same_bits(res["block_default"], res["explicit"])


# ---------------------------------------------------------------------------------------------
# the dataset wrapper: its function strings, its jobs, parameters.json, the MATLAB-name layer and
# the command lines
# ---------------------------------------------------------------------------------------------


def _dataset_kw(psf):
    return {
        "channel_patterns": ["CamA_ch0"],
        "psf_fullpaths": [psf],
        "dz": 0.3,
        "dz_psf": 0.3,
        "edge_erosion": 0,
        "parse_cluster": False,
        "gpu_job": False,
    }


@pytest.fixture
def func_strs(monkeypatch):
    from petakit5d.decon import dataset as D

    seen: list[str] = []
    real = D._Loop._func_str

    def keep(self, *a, **k):
        s = real(self, *a, **k)
        seen.append(s)
        return s

    monkeypatch.setattr(D._Loop, "_func_str", keep)
    return seen


def test_the_dataset_runs_omw_with_2_iterations_and_records_them(calls, func_strs, tmp_path):
    from petakit5d.decon import dataset as D

    d, fn, psf = _files(tmp_path)
    for arm, given in (("default", {}), ("explicit", EXPLICIT)):
        calls.clear()
        func_strs.clear()
        rl.clear_otf_cache()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            D.decon_dataset([d], result_dir_name=arm, **_dataset_kw(psf), **given)
        assert calls == [("omw", 2.0)]
        assert func_strs and all("'deconIter',2,'RLMethod','omw'" in s for s in func_strs)
        for s in func_strs:
            t = D.frame_task(s).kwargs
            assert t["rl_method"] == "omw" and float(t["decon_iter"]) == 2
        params = json.loads(open(d + f"{arm}/parameters.json").read())
        assert params["RLMethod"] == "omw" and params["deconIter"] == 2
        assert os.path.isfile(d + f"{arm}/psfgen/PSF_omw.tif")
    same_bits(_read(d + f"default/{NAME}.tif"), _read(d + f"explicit/{NAME}.tif"))


@pytest.mark.parametrize(
    ("given", "want"),
    [
        ({"rl_method": "simplified"}, ("simplified", 15)),
        ({"rl_method": "simplified", "decon_iter": 2}, ("simplified", 2)),
        ({"rl_method": "omw", "decon_iter": 15}, ("omw", 15)),
        ({"decon_iter": 3}, ("omw", 3)),
    ],
)
def test_the_dataset_keeps_what_is_given(calls, func_strs, tmp_path, given, want):
    from petakit5d.decon import dataset as D

    d, fn, psf = _files(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        D.decon_dataset([d], **_dataset_kw(psf), **given)
    assert calls == [(want[0], float(want[1]))]
    assert all(f"'deconIter',{want[1]},'RLMethod','{want[0]}'" in s for s in func_strs)
    params = json.loads(open(d + "matlab_decon/parameters.json").read())
    assert (params["RLMethod"], params["deconIter"]) == want


def test_a_1x0_empty_counts_as_not_given(calls, func_strs, tmp_path):
    """decon_dataset and the MATLAB-name layer take a 1-by-0 deconIter as left out (no NaN in the
    function string, no undeconvolved result)"""
    from petakit5d import matlab
    from petakit5d.decon import dataset as D

    d, fn, psf = _files(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        D.decon_dataset([d], result_dir_name="py", decon_iter=np.zeros((1, 0)), **_dataset_kw(psf))
        matlab.XR_decon_data_wrapper(
            [d], **_matlab_kw(psf), resultDirName="ml", deconIter=np.zeros((1, 0))
        )
    assert calls == [("omw", 2.0), ("omw", 2.0)]
    assert func_strs and all("'deconIter',2,'RLMethod','omw'" in s for s in func_strs)
    for arm in ("py", "ml"):
        params = json.loads(open(d + f"{arm}/parameters.json").read())
        assert (params["RLMethod"], params["deconIter"]) == ("omw", 2)


@POSIX
def test_the_datasets_slurm_jobs_carry_the_resolved_values(tmp_path, fake_slurm, monkeypatch):
    """cluster mode: the task records submitted (call.json) name 'omw' and 2, and run so"""
    from petakit5d.decon import dataset as D
    from petakit5d.jobs.tasks import run_record

    submitted: list[dict] = []
    real = single.submit_single_job

    def spy(task, *a, **kw):
        r = real(task, *a, **kw)
        if r[2] > 0:
            submitted.append(task.record())
        return r

    monkeypatch.setattr(single, "submit_single_job", spy)
    monkeypatch.setattr(jfiles, "wait_for_files", lambda g, t: False)
    d, fn, psf = _files(tmp_path)
    logs = tmp_path / "logs"
    logs.mkdir()
    kw = _dataset_kw(psf)
    kw.update(parse_cluster=True, job_log_dir=str(logs), max_trial_num=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        D.decon_dataset([d], **kw)
    assert fake_slurm.call_count("sbatch") == 1 and len(submitted) == 1
    t = submitted[0]["kwargs"]
    assert t["rl_method"] == "omw" and float(t["decon_iter"]) == 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_record(submitted[0])
    rl.clear_otf_cache()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        D.decon_dataset([d], result_dir_name="local", **_dataset_kw(psf), **EXPLICIT)
    same_bits(_read(d + f"matlab_decon/{NAME}.tif"), _read(d + f"local/{NAME}.tif"))


def _matlab_kw(psf):
    return {
        "channelPatterns": ["CamA_ch0"],
        "psfFullpaths": [psf],
        "dz": 0.3,
        "dzPSF": 0.3,
        "EdgeErosion": 0,
        "parseCluster": False,
        "GPUJob": False,
    }


@pytest.mark.parametrize(
    ("given", "want"),
    [
        ({}, ("omw", 2)),
        ({"RLMethod": "simplified"}, ("simplified", 15)),
        ({"RLMethod": "simplified", "deconIter": 15}, ("simplified", 15)),
        ({"RLMethod": "omw", "deconIter": []}, ("omw", 2)),
        ({"deconIter": 5}, ("omw", 5)),
    ],
)
def test_the_matlab_name_layer_takes_the_ports_defaults(calls, tmp_path, given, want):
    from petakit5d import matlab

    d, fn, psf = _files(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        matlab.XR_decon_data_wrapper([d], **_matlab_kw(psf), **given)
    assert calls == [(want[0], float(want[1]))]
    params = json.loads(open(d + "matlab_decon/parameters.json").read())
    assert (params["RLMethod"], params["deconIter"]) == want


def test_the_matlab_name_layer_of_the_frame_task(calls, tmp_path):
    from petakit5d import matlab

    d, fn, psf = _files(tmp_path)
    common = ("PSFfile", psf, "dzPSF", 0.3, "EdgeErosion", 0, "parseCluster", False)
    matlab.XR_RLdeconFrame3D(fn, 0.108, 0.3, d + "a", *common)
    matlab.XR_RLdeconFrame3D(fn, 0.108, 0.3, d + "b", *common, "RLMethod", "simplified")
    assert calls == [("omw", 2.0), ("simplified", 15.0)]


def test_pk5d_runs_omw_with_2_iterations(calls, tmp_path):
    from petakit5d.cli.main import main

    d, fn, psf = _files(tmp_path)
    argv = [
        "decon_dataset", d, "--channel-patterns", '["CamA_ch0"]', "--psf-fullpaths",
        json.dumps([psf]), "--dz", "0.3", "--dz-psf", "0.3", "--edge-erosion", "0",
        "--parse-cluster=false",
    ]  # fmt: skip
    err = io.StringIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(argv, stdout=io.StringIO(), stderr=err) == 0, err.getvalue()
        assert main([*argv, "--result-dir-name", "s", "--rl-method", "simplified"],
                    stdout=io.StringIO(), stderr=err) == 0, err.getvalue()  # fmt: skip
    assert calls == [("omw", 2.0), ("simplified", 15.0)]


def test_pk5d_master_runs_omw_with_2_iterations(calls, tmp_path):
    from petakit5d.cli.master import main

    d, fn, psf = _files(tmp_path)
    argv = [
        "XR_decon_data_wrapper", "{'" + d + "'}", "channelPatterns", "{'CamA_ch0'}",
        "psfFullpaths", "{'" + psf + "'}", "dz", "0.3", "dzPSF", "0.3", "EdgeErosion", "0",
        "parseCluster", "false",
    ]  # fmt: skip
    out, err = io.StringIO(), io.StringIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(argv, stdout=out, stderr=err) == 0, err.getvalue()
        assert main([*argv, "resultDirName", "s", "RLMethod", "simplified"],
                    stdout=out, stderr=err) == 0, err.getvalue()  # fmt: skip
    assert calls == [("omw", 2.0), ("simplified", 15.0)]
    params = json.loads(open(d + "matlab_decon/parameters.json").read())
    assert (params["RLMethod"], params["deconIter"]) == ("omw", 2)
