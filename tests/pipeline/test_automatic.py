"""The microscope pipeline (petakit5d.pipeline.automatic, task P02) against MATLAB's
XR_microscopeAutomaticProcessing (the oracle tree's), and AutomaticProcessingTest in intent.

Oracle cases ``pipeline.<scene>``: each side gets the same dataset folders (tiles cut from a raw
volume along y, their image list, flat-field and background images), then runs the pipeline
in local mode (MATLAB's function, the port's through its MATLAB-name layer, with the same
arguments). Compared: every file the runs wrote (the DS and DSR results and their MIPs, the
stitched volumes, their MIPs and stitch information, the stitching's parameters files, the
pixel-size markers), zarr by voxels and metadata after the axis mapping. Scenes: the parameter
sets of the demos (demo_microscope_pipeline_single_dataset: two cameras, two time points, flat
field, stitching; ..._nostitch; ..._multiple_dataset: two datasets with an image list each),
the separate deskew and rotation, deskew only, zarr results, partial files, an input box, a
blend method, resampling (a factor with rx != ry, which the stitching reads as [y x z]),
overwrite, and MATLAB's errors and warnings.

The pytest functions port AutomaticProcessingTest's methods (local mode, and cluster mode
against the fake Slurm: the waits, the last tries, task runners, the stitching job after the
deskew jobs, the deskew marker, results other nodes just made, streaming with files that come
during the run) and test the pipeline's own logic (its function strings and their values,
MATLAB's quirks). A real-Slurm test (``cluster``) checks that cluster mode makes the local
mode's trees.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import struct
import time
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from petakit5d.core.paths import slash_path
from petakit5d.io import read_tiff, read_zarr, write_zarr
from petakit5d.jobs import files as jfiles
from petakit5d.jobs import single
from petakit5d.pipeline import automatic as A
from petakit5d.pipeline import datasets
from petakit5d.stitch import distance as sd
from petakit5d.testing import oracle, slurm_fake, synth
from petakit5d.testing.cases import Case, InPath, Tree
from petakit5d.testing.compare import tree
from petakit5d.testing.synth import CounterRNG, cut_tiles, stitch_tile_name, write_stitch_tiles

fake_slurm = slurm_fake.fake_slurm  # (the fixture)

POSIX = pytest.mark.skipif(os.name == "nt", reason="The fake Slurm needs a POSIX shell.")
LINUX = pytest.mark.skipif(
    not os.sys.platform.startswith("linux"), reason="Task runners run on Linux only."
)

PX = 0.108
DZ = 0.3
SKEW = 32.45
RAW = (24, 56, 40)  # (z, y, x) of the raw volume: not cubic
TILE_Y = 36  # tiles along y overlapping by 16 rows: rows 0-35 and 20-55
STARTS = [(0, 0, 0), (0, 20, 0)]
STITCH = "Scan_Iter_{it:04d}_0000_Cam{cam}_ch0_CAM1_stack0000_488nm_0000000msec_0000000000msecAbs"
ERRORS = (A.AutomaticProcessingError, ValueError, IndexError, RuntimeError, OSError)


def raw_volume(seed: int = 0, shape=RAW) -> np.ndarray:
    """beads on a background of 200 with noise, (z, y, x) uint16"""
    nz, ny, nx = shape
    pos = [(4 + (k * 5 + seed) % (nz - 8), 3 + (k * 13) % (ny - 6), 4 + (k * 7) % (nx - 8))
           for k in range(8)]  # fmt: skip
    vol = synth.beads(shape, pos, 1.5, 2000.0, 200.0)
    noise = CounterRNG(seed, f"p02/{nz}x{ny}x{nx}").integers(0, 40, shape, dtype=np.uint16)
    return np.ascontiguousarray(np.floor(vol).astype(np.uint16) + noise)


def tiles_of(vol: np.ndarray) -> list[dict]:
    return cut_tiles(vol, STARTS, (RAW[0], TILE_Y, RAW[2]), (PX * 2, PX, PX))


def ff_images(folder: Path, cams) -> None:
    """flat fields falling off to about half at the right edge, and a background of 100"""
    ny, nx = TILE_Y, RAW[2]
    ramp = 1100 - (np.arange(nx, dtype=np.int64) * 500) // (nx - 1)
    for c, cam in enumerate(cams):
        ff = np.broadcast_to((100 + ramp * (c + 1)).astype(np.uint16), (ny, nx))
        synth.write_tiff(folder / f"ff_{cam}.tif", np.ascontiguousarray(ff))
        synth.write_tiff(folder / f"bg_{cam}.tif", np.full((ny, nx), 100, np.uint16))


def dataset(cams=("A", "B"), iters=(0,), ff=False, parts=1, seed=0, sub="d"):
    """a dataset folder (``sub`` of the tree): per time point and camera the two tiles of a raw
    volume (partial files with parts > 1) and their image list ImageList.csv; flat-field images
    FF/ff_<cam>.tif and FF/bg_<cam>.tif"""

    def make(folder):
        d = Path(folder) / sub
        d.mkdir(parents=True, exist_ok=True)
        for it in iters:
            for k, cam in enumerate(cams):
                tiles = tiles_of(raw_volume(seed + 10 * it + k))
                if parts == 1:
                    write_stitch_tiles(str(d), tiles, cam=cam, iter=it)
                    continue
                for t in tiles:
                    name = stitch_tile_name(t["idx"], cam, it)
                    edges = np.linspace(0, RAW[0], parts + 1).astype(int)
                    for p in range(parts):
                        fn = name if p == 0 else f"{name}_part{p:04d}"
                        synth.write_tiff(d / f"{fn}.tif", t["im"][edges[p] : edges[p + 1]])
        if ff:
            (d / "FF").mkdir()
            ff_images(d / "FF", cams)

    return make


def two_datasets(folder):
    for k, sub in enumerate(("d1", "d2")):
        dataset(cams=("A",), seed=7 * k + 1, sub=sub)(folder)


def existing(folder):
    """a dataset whose first file has a DSR result (7s) already"""
    dataset(cams=("A",), sub="")(folder)
    (Path(folder) / "DSR").mkdir()
    name = stitch_tile_name((0, 0, 0), "A", 0)
    synth.write_tiff(Path(folder) / "DSR" / f"{name}.tif", np.full((3, 4, 5), 7, np.uint16))


# MATLAB's cd to the repository root changes nothing in the work folder
_CODE = (
    "p = in{1}; if ischar(p), p = {p}; end; p = cellfun(@(x) [in{2}, x], p, 'unif', 0); "
    "a = in{3}; for k = 1 : numel(a), if ischar(a{k}) && startsWith(a{k}, '@d/'), "
    "a{k} = [in{2}, a{k}(4 : end)]; elseif iscell(a{k}), for j = 1 : numel(a{k}), "
    "if startsWith(a{k}{j}, '@d/'), a{k}{j} = [in{2}, a{k}{j}(4 : end)]; end, end, end, end; "
    "XR_microscopeAutomaticProcessing(p, a{:}); out = {};"
)


def _expand(v, d):
    if isinstance(v, str) and v.startswith("@d/"):
        return d + v[3:]
    if isinstance(v, list) and all(isinstance(x, str) for x in v):
        return [_expand(x, d) for x in v]
    return v


@contextlib.contextmanager
def matlabs_dz_recorded():
    """MATLAB doesn't tell its stitching the z step (parity row PL4), so the parameters files of
    its stitching hold the function's default, 0.5: here each has to hold the call's in the port,
    and is written with MATLAB's, so that everything else in the trees is compared as it is"""
    from petakit5d.stitch import dataset as SD

    real = SD._save_parameters

    def save(root, pr):
        assert (pr["xyPixelSize"], pr["dz"], pr["skewAngle"]) == (PX, DZ, SKEW)
        real(root, {**pr, "dz": 0.5})

    with mock.patch.object(SD, "_save_parameters", save):
        yield


def matlabs_tiles_of_processed(data_path, processed_dir_str, ext):
    """MATLAB's names of a list's tiles where the processed ones are ``ext`` and the raw ones
    aren't: the processed ones that are there at the start, in local mode the first tile only
    (parity row ST8; the port's stitched volume with all the tiles is checked by
    test_tiles_of_the_other_format_are_all_stitched)"""
    from petakit5d.core.paths import matlab_dir

    return [e.name for e in matlab_dir(f"{data_path}{processed_dir_str}/*{ext}")], []


def p_pipeline(sub, d, args):
    from petakit5d import matlab
    from petakit5d.stitch import imagelist as IL

    paths = [d + s for s in (sub if isinstance(sub, list) else [sub])]
    if "saveZarr" in args:
        # (MATLAB's files: a processed copy of each tile; parity row ST9)
        args = [*args, "saveProcessedTiles", True]
    with (
        matlabs_dz_recorded(),
        mock.patch.object(IL, "_tiles_of_processed", matlabs_tiles_of_processed),
    ):
        matlab.XR_microscopeAutomaticProcessing(paths, *[_expand(a, d) for a in args])
    return []


BASE = [
    "xyPixelSize", PX, "dz", DZ, "reverse", True, "streaming", False, "parseCluster", False,
    "cpusPerTask", 4,
]  # fmt: skip
FF = ["FFCorrection", True, "lowerLimit", 0.4, "constOffset", 1,
      "FFImagePaths", ["@d/d/FF/ff_B.tif", "@d/d/FF/ff_A.tif"],
      "backgroundPaths", ["@d/d/FF/bg_B.tif", "@d/d/FF/bg_A.tif"]]  # fmt: skip
STITCH_ON = ["stitch", True, "imageListFullpaths", "@d/d/ImageList.csv", "axisOrder", "-x,y,z"]
# (the stitching's .mat files hold MATLAB's inputParser object ip, which the port's don't: S08's
# listed difference)
_TREE = tree(ignore_vars=("t", "t1", "ip"))


def pl_case(cid, make, *args, sub="d/", error=False, marks=()):
    return Case(
        f"pipeline.{cid}",
        code=_CODE,
        nargout=0,
        args=[sub, InPath("d"), [*BASE, *args]],
        python=p_pipeline,
        inputs={"d": Tree(make, "d")},
        expect_error=error,
        py_error=ERRORS,
        tree=_TREE,
        marks=marks,
    )


def _cases():
    demo = dataset(cams=("B", "A"), iters=(0, 1), ff=True)
    one = dataset(cams=("A",))
    chs = ["channelPatterns", ["CamB_ch0", "CamA_ch0"]]
    cha = ["channelPatterns", ["CamA_ch0"]]
    slow = ("slow",)
    return [
        # demo_microscope_pipeline_single_dataset's parameters
        pl_case(
            "single_dataset",
            demo,
            *chs,
            "save16bit",
            [True, True],
            "overwrite",
            False,
            "deskew",
            True,
            "rotate",
            True,
            *STITCH_ON,
            *FF,
            "minModifyTime",
            1,
            "maxModifyTime",
            10,
            "maxWaitLoopNum",
            10,
            "configFile",
            "",
            "mccMode",
            False,
            marks=slow,
        ),  # fmt: skip
        # demo_microscope_pipeline_single_dataset_nostitch's
        pl_case(
            "nostitch",
            demo,
            *chs,
            "save16bit",
            [True, True],
            "deskew",
            True,
            "rotate",
            True,
            "stitch",
            False,
            "DSRCombined",
            True,
            *FF,
        ),  # fmt: skip
        # demo_microscope_pipeline_multiple_dataset's (two datasets, an image list each)
        pl_case(
            "multiple_datasets",
            two_datasets,
            *cha,
            "save16bit",
            [True, True],
            "stitch",
            True,
            "DSRCombined",
            True,
            "imageListFullpaths",
            ["@d/d1/ImageList.csv", "@d/d2/ImageList.csv"],
            "axisOrder",
            "-x,y,z",
            "FFCorrection",
            False,
            sub=["d1/", "d2/"],
            marks=slow,
        ),  # fmt: skip
        # (AutomaticProcessingTest/imageListsStayWithTheirDatasets) datasets given out of order:
        # the image lists follow the sorted data paths
        pl_case(
            "datasets_out_of_order",
            two_datasets,
            *cha,
            "stitch",
            True,
            "DSRCombined",
            True,
            "imageListFullpaths",
            ["@d/d2/ImageList.csv", "@d/d1/ImageList.csv"],
            "axisOrder",
            "-x,y,z",
            sub=["d2/", "d1/"],
            marks=slow,
        ),  # fmt: skip
        pl_case("separate", one, *cha, "DSRCombined", False),
        pl_case("deskew_only", one, *cha, "rotate", False),
        pl_case("deskew_only_separate", one, *cha, "rotate", False, "DSRCombined", False),
        pl_case("save_zarr_stitch", one, *cha, "saveZarr", True, *STITCH_ON, marks=slow),
        pl_case("partial_files", dataset(cams=("A",), parts=2), *cha),
        pl_case("input_bbox", one, *cha, "inputBbox", [3, 5, 2, 30, 38, 20]),
        pl_case(
            "blend_feather",
            one,
            *cha,
            "blendMethod",
            "feather",
            "edgeArtifacts",
            0,
            *STITCH_ON,
            marks=slow,
        ),  # fmt: skip
        # a factor with rx != ry: the stitching gets it as [y x z]
        pl_case(
            "resample_rx_ry", one, *cha, "resampleFactor", [1.5, 1, 1], *STITCH_ON, marks=slow
        ),  # fmt: skip
        pl_case("resample_xy_isotropic", one, *cha, "resampleType", "xy_isotropic"),
        pl_case("existing", existing, *cha, sub=""),
        pl_case("existing_overwrite", existing, *cha, "overwrite", [False, True, False], sub=""),
        pl_case("flip_zstack", one, *cha, "flipZstack", True, "save16bit", [False, True]),
        # the image list missing: a warning, no stitching, its folder made all the same
        pl_case(
            "image_list_missing", one, *cha, "stitch", True, "imageListFullpaths", "@d/d/none.csv"
        ),  # fmt: skip
        # MATLAB's errors
        pl_case("ff_count", one, *cha, "FFCorrection", True, error=True),
        pl_case(
            "ff_missing",
            one,
            *cha,
            "FFCorrection",
            True,
            "FFImagePaths",
            ["@d/d/x.tif"],
            "backgroundPaths",
            ["@d/d/x.tif"],
            error=True,
        ),  # fmt: skip
        # one save16bit value for both steps (MATLAB's index error until e3fbccc)
        pl_case("save16bit_one_stitch", one, *cha, "save16bit", True, *STITCH_ON),
    ]


CASES = _cases()

# MATLAB on Windows (ispc) writes the stitching's feather distance maps into imdist/ itself, not
# imdist/<first tile>/, and so does the port there: the references that hold such maps, made on
# Linux, hold the other folder and paths. The Windows layout is tested on every system by
# forcing that branch (stitch/test_dataset.py::test_feather_maps_under_the_windows_rule).
_WINDOWS_MAPS = (
    "the feather distance maps go into imdist/ on Windows (MATLAB's ispc branch); this "
    "reference is MATLAB's on Linux (imdist/<first tile>/): "
    "stitch/test_dataset.py::test_feather_maps_under_the_windows_rule covers it"
)


def _maps_in_tile_folder(case: Case) -> bool:
    """whether the case's MATLAB reference holds files in a folder of imdist/"""
    files = oracle.reference(case).files
    return files is not None and any(re.search(r"(^|/)imdist/[^/]+/", n) for n in files.names())


@oracle.parametrize(CASES)
def test_matlab(case, tmp_path):
    if sd._is_pc() and _maps_in_tile_folder(case):
        pytest.skip(_WINDOWS_MAPS)
    oracle.check(case, tmp_path)


# ------------------------------------------------------------------------------------------
# AutomaticProcessingTest in intent
# ------------------------------------------------------------------------------------------

LOCAL = {
    "xy_pixel_size": PX,
    "dz": DZ,
    "reverse": True,
    "channel_patterns": ("CamA_ch0",),
    "streaming": False,
    "parse_cluster": False,
    "cpus_per_task": 4,
}
SMALL = (8, 16, 16)  # (z, y, x) of the tiles of the cluster tests


def dp(path) -> str:
    """a data folder with a trailing separator, as the MATLAB tests give them"""
    s = str(path)
    return s if s.endswith(("/", "\\")) else s + "/"


def tile_fn(data, ch: str = "CamA_ch0", yi: int = 0) -> str:
    return (
        f"{dp(data)}Scan_Iter_0000_0000_{ch}_CAM1_stack0000_488nm_0000000msec_0000000000msecAbs_"
        f"000x_{yi:03d}y_000z_0000t.tif"
    )


def dsr_of(fn: str) -> str:
    folder, name = os.path.split(fn)
    return f"{folder}/DSR/{name}"


def run(paths, **kw):
    A.automatic_processing(paths, **{**LOCAL, **kw})


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype and a.shape == b.shape, (a.dtype, b.dtype, a.shape, b.shape)
    np.testing.assert_array_equal(a, b)


def two_tiles(root: Path, raw=None):
    """two tiles of one volume, overlapping in y, and their image list (writeTwoTiles)"""
    data = root / "data"
    raw = raw_volume() if raw is None else raw
    _, csv = write_stitch_tiles(dp(data), tiles_of(raw))
    return dp(data), csv


def stitched(data, it: int = 0, cam: str = "A", folder: str = "matlab_stitch") -> str:
    return f"{dp(data)}{folder}/{STITCH.format(it=it, cam=cam)}.zarr"


def test_flat_field_and_deskew_rotate(tmp_path):
    """(flatFieldAndDeskewRotate) two channels with their flat-field and background images: the
    DSR of each equals the file's deskew/rotation with the flat field run directly"""
    from petakit5d.deskew_rotate import deskew_rotate_file

    data, ref = tmp_path / "data", tmp_path / "ref"
    for d in (data, ref):
        dataset(cams=("B", "A"), ff=True, sub="")(d)
    run(dp(data), channel_patterns=("CamB_ch0", "CamA_ch0"), ff_correction=True,
        const_offset=1, ff_image_paths=[f"{data}/FF/ff_B.tif", f"{data}/FF/ff_A.tif"],
        background_paths=[f"{data}/FF/bg_B.tif", f"{data}/FF/bg_A.tif"])  # fmt: skip
    for cam in ("A", "B"):
        fn = tile_fn(ref, f"Cam{cam}_ch0")
        deskew_rotate_file(
            fn, PX, DZ, skew_angle=SKEW, reverse=True, ff_correction=True,
            ff_image=f"{ref}/FF/ff_{cam}.tif", background_image=f"{ref}/FF/bg_{cam}.tif",
            const_offset=1, lower_limit=0.4, rotate=True,
        )  # fmt: skip
        got = read_tiff(dsr_of(tile_fn(data, f"Cam{cam}_ch0")))
        assert got.dtype == np.uint16
        same(got, read_tiff(dsr_of(fn)))
        name = os.path.basename(fn)[:-4]
        assert os.path.isfile(f"{data}/DSR/MIPs/{name}_MIP_z.tif")


def test_demo_parameter_sets_are_accepted(tmp_path):
    """(demoParameterSetIsAccepted) the demos' Save16bit (they once passed 4 values) is taken;
    the demos come from the oracle tree, so this runs in the cluster suites, not in GitHub's CI"""
    from petakit5d import matlab
    from petakit5d.params import literal
    from petakit5d.params.values import to_plain

    tree = oracle.oracle_dir()
    if tree is None:
        pytest.skip("no oracle tree (PETAKIT5D_ORACLE_DIR) with the MATLAB demos")
    demos = tree / "demos"
    names = ("demo_microscope_pipeline_single_dataset",
             "demo_microscope_pipeline_single_dataset_nostitch",
             "demo_microscope_pipeline_multiple_dataset")  # fmt: skip
    missing = [n for n in names if not (demos / f"{n}.m").is_file()]
    assert not missing, f"the oracle tree {tree} has no demos {missing}"
    data = tmp_path / "data"
    data.mkdir()
    synth.write_tiff(tile_fn(data), raw_volume())
    for n in names:
        m = re.search(r"(?m)^\s*Save16bit\s*=\s*([^;\r\n]+);", (demos / f"{n}.m").read_text())
        assert m, f"{n} no longer sets Save16bit."
        save16 = to_plain(literal.parse(m.group(1)))
        matlab.XR_microscopeAutomaticProcessing(
            dp(data), "xyPixelSize", PX, "dz", DZ, "Reverse", True, "ChannelPatterns",
            ["CamA_ch0"], "Save16bit", save16, "Overwrite", False, "Streaming", False,
            "Deskew", True, "Rotate", True, "Stitch", False, "DSRCombined", True,
            "minModifyTime", 1, "maxModifyTime", 10, "maxWaitLoopNum", 10, "parseCluster", False,
            "cpusPerTask", 4, "configFile", "", "mccMode", False,
        )  # fmt: skip
    assert os.path.isfile(dsr_of(tile_fn(data)))


# -- cluster mode against the fake Slurm ----------------------------------------------------


@pytest.fixture
def pauses(monkeypatch):
    """the waits' pauses, without waiting (the fake clock moves by each pause)"""
    now = [0.0]
    calls: list[float] = []

    def pause(t):
        calls.append(t)
        now[0] += t

    monkeypatch.setattr(jfiles, "_pause", pause)
    monkeypatch.setattr(jfiles, "_clock", lambda: now[0])
    return calls


@pytest.fixture
def submitted(monkeypatch):
    """the task record of each sbatch submission, in order"""
    out: list[dict] = []
    real = single.submit_single_job

    def spy(task, *a, **kw):
        r = real(task, *a, **kw)
        if r[2] > 0:
            out.append(task.record())
        return r

    monkeypatch.setattr(single, "submit_single_job", spy)
    return out


def small_tiles(data: Path, n: int) -> list[str]:
    data.mkdir(parents=True, exist_ok=True)
    fns = [tile_fn(data, yi=y) for y in range(n)]
    for fn in fns:
        synth.write_tiff(fn, np.zeros(SMALL, np.uint16))
    return fns


def cluster(paths, logs: Path, **kw):
    logs.mkdir(exist_ok=True)
    kw = {"parse_cluster": True, "job_log_dir": str(logs), **kw}
    run(paths, **kw)


def wait_pauses(pauses, n: int) -> None:
    """(verifyWaitsOfASecond) the pipeline went on within a second of the results: n waits of a
    second, the last of which saw them"""
    assert pauses == [1.0] * n, pauses


def refuse_task(monkeypatch, task_id: int) -> list[int]:
    """Slurm refuses the job of one task for good, and takes the others (parity row J4); the list
    of the times it was asked for"""
    from petakit5d.jobs.refusals import JobRefusedError

    real, asked = single.submit_single_job, []

    def spy(task, job_id, tid, **kw):
        if tid == task_id:
            asked.append(tid)
            raise JobRefusedError("Requested node configuration is not available")
        return real(task, job_id, tid, **kw)

    monkeypatch.setattr(single, "submit_single_job", spy)
    return asked


@POSIX
def test_a_refused_file_does_not_end_the_pipeline(
    tmp_path, fake_slurm, pauses, monkeypatch, capsys
):
    fns = small_tiles(tmp_path / "data", 3)
    asked = refuse_task(monkeypatch, 2)
    cluster(dp(tmp_path / "data"), tmp_path / "logs", max_trial_num=2)
    assert asked == [2], "the refused file was submitted again"
    assert fake_slurm.call_count("sbatch") == 4
    said = capsys.readouterr()
    assert said.err.count("is given up") == 1 and Path(dsr_of(fns[1])).name in said.err
    # (the fake jobs of the others make no results)
    names = ", ".join(Path(f).stem for f in fns)
    assert f"The processing ends: 3 results not made: {names}" in said.out


@POSIX
def test_a_refused_file_ends_with_any_limit_of_tries(
    tmp_path, fake_slurm, pauses, monkeypatch, capsys
):
    small_tiles(tmp_path / "data", 1)
    asked = refuse_task(monkeypatch, 1)
    cluster(dp(tmp_path / "data"), tmp_path / "logs", max_trial_num=np.inf)
    assert asked == [1], "the refused file was submitted again"
    assert "The processing ends: 1 result not made" in capsys.readouterr().out


@POSIX
def test_the_command_line_ends_with_1_without_all_results(tmp_path, fake_slurm, pauses, capsys):
    """(parity row TL1) the fake jobs make no results; the function itself doesn't raise"""
    from petakit5d.cli.main import main

    small_tiles(tmp_path / "data", 1)
    (tmp_path / "logs").mkdir()
    kw = {**LOCAL, "parse_cluster": True, "job_log_dir": str(tmp_path / "logs"), "max_trial_num": 1}
    argv = [f"--{k.replace('_', '-')}={json.dumps(v)}" for k, v in kw.items()]
    with pytest.warns(single.SingleJobWarning, match="The processing ends: 1 result not made"):
        assert main(["automatic_processing", dp(tmp_path / "data"), *argv]) == 1


@pytest.mark.parametrize("made", [("DS",), ("DSR",), ("DS", "DSR"), ()], ids="-".join)
def test_a_missing_result_beside_a_made_one_is_named(tmp_path, monkeypatch, capsys, made):
    """(parity row TL1) without dsr_combined a file has a result in DS and one in DSR: one is there
    from an earlier run and the other can't be made. With DSR there nothing was said, and pk5d
    ended with 0. The line says which, as both have the file's name"""
    from petakit5d.cli.main import main

    (fn,) = small_tiles(tmp_path / "data", 1)
    for folder in made:
        p = Path(dsr_of(fn).replace("/DSR/", f"/{folder}/"))
        p.parent.mkdir()
        p.touch()
    monkeypatch.setattr(A._State, "_run_here", lambda self, s: None)
    kw = {**LOCAL, "dsr_combined": False, "max_trial_num": 1}
    argv = [f"--{k.replace('_', '-')}={json.dumps(v)}" for k, v in kw.items()]
    argv = ["automatic_processing", dp(tmp_path / "data"), *argv]
    left = [f"{x}/{Path(fn).stem}" for x in ("DS", "DSR") if x not in made]
    if not left:
        with warnings.catch_warnings():
            warnings.simplefilter("error", single.SingleJobWarning)
            assert main(argv) == 0
        return
    line = f"The processing ends: {len(left)} result{'s'[: len(left) - 1]} not made: "
    line += ", ".join(left)
    with pytest.warns(single.SingleJobWarning, match=f"^{line}$"):
        assert main(argv) == 1
    assert line + "\n" in capsys.readouterr().out


@POSIX
@pytest.mark.parametrize("made", ["DS", "DSR"])
def test_a_failed_job_beside_an_earlier_result_is_tried_again(
    tmp_path, fake_slurm, pauses, monkeypatch, capsys, made
):
    """(parity row TL1) without dsr_combined, on a cluster: with the file's DSR of an earlier run
    there its job, which made no DS, counted as finished: no other try, and the run never ended"""
    (fn,) = small_tiles(tmp_path / "data", 1)
    p = Path(dsr_of(fn).replace("/DSR/", f"/{made}/"))
    p.parent.mkdir()
    p.touch()
    pause = jfiles._pause

    def limited(t):
        assert len(pauses) < 1000, "the run did not end"
        pause(t)

    monkeypatch.setattr(jfiles, "_pause", limited)
    kw = {"dsr_combined": False, "max_trial_num": 2}
    with pytest.warns(single.SingleJobWarning, match="The processing ends: 1 result not made"):
        cluster(dp(tmp_path / "data"), tmp_path / "logs", **kw)
    assert fake_slurm.call_count("sbatch") == 2
    assert f"not made: {'DS' if made == 'DSR' else 'DSR'}/" in capsys.readouterr().out


def test_a_volume_skipped_until_its_last_tile_comes_is_no_missing_result(
    tmp_path, monkeypatch, capsys
):
    """(parity row TL1) the pipeline's stitching skips the second time point while it has fewer
    tiles than the first ('primaryFirst'), and makes it later in the run: pk5d ends with 0"""
    from petakit5d.cli.main import main

    data, csv = tiles_at(tmp_path, 0.108, 0.3)
    acq = _Acquisition(monkeypatch)
    lines = Path(csv).read_text().splitlines()
    first = sorted(Path(data).glob("*.tif"))
    for p in first:
        _age(p, 5)
        later = p.with_name(p.name.replace("Iter_0000_", "Iter_0001_"))
        if p != first[-1]:
            shutil.copy(p, later)
            _age(later, 5)

    def come():
        if acq.t >= 3 and not later.exists():
            shutil.copy(first[-1], later)
            os.utime(later, (time.time(),) * 2)

    acq._come = come
    more = [x.replace("Iter_0000_", "Iter_0001_") for x in lines[1:]]
    Path(csv).write_text("\n".join([*lines, *more]) + "\n")
    kw = {**LOCAL, "streaming": True, "dz": 0.3, "stitch": True, "image_list_fullpaths": [csv],
          "axis_order": "-x,y,z", "xcorr_mode": "primaryFirst"}  # fmt: skip
    argv = [f"--{k.replace('_', '-')}={json.dumps(v)}" for k, v in kw.items()]
    with warnings.catch_warnings():
        warnings.simplefilter("error", single.SingleJobWarning)
        assert main(["automatic_processing", data, *argv]) == 0
    assert "skip it!" in capsys.readouterr().out
    assert [os.path.isdir(stitched(data, it)) for it in range(2)] == [True, True]


@pytest.mark.parametrize("lists", [["none.csv"], []], ids=["mistyped", "none"])
def test_a_stitching_switched_off_is_a_missing_result(tmp_path, capsys, lists):
    """(parity row TL1) for want of the image list; the tiles are processed, and pk5d ends with 1"""
    from petakit5d.cli.main import main

    data, _ = tiles_at(tmp_path, 0.108, 0.3)
    kw = {**LOCAL, "dz": 0.3, "stitch": True, "image_list_fullpaths": [data + x for x in lists]}
    argv = [f"--{k.replace('_', '-')}={json.dumps(v)}" for k, v in kw.items()]
    with pytest.warns(UserWarning, match="set stitch option as False|does not match that of"):
        assert main(["automatic_processing", data, *argv]) == 1
    assert "The processing ends: nothing was stitched" in capsys.readouterr().out
    assert len(list(Path(data, "DSR").glob("*.tif"))) == 2
    kw["stitch"] = False
    argv = [f"--{k.replace('_', '-')}={json.dumps(v)}" for k, v in kw.items()]
    assert main(["automatic_processing", data, *argv]) == 0


@POSIX
def test_cluster_mode_wait_grows_with_unfinished_files(tmp_path, fake_slurm, monkeypatch):
    """(clusterModeWaitGrowsWithUnfinishedFiles) 0.3 s per unfinished file, for their results"""
    fns = small_tiles(tmp_path / "data", 20)
    calls = []
    monkeypatch.setattr(jfiles, "wait_for_files", lambda g, t: calls.append((g, t)) or False)
    cluster(dp(tmp_path / "data"), tmp_path / "logs", max_trial_num=2)
    assert fake_slurm.call_count("sbatch") == 40
    assert [t for _, t in calls] == pytest.approx([6.0, 6.0])
    awaited = [re.sub("/+", "/", p) for p in calls[0][0][0]]
    assert sorted(awaited) == sorted(re.sub("/+", "/", dsr_of(f)) for f in fns)


@POSIX
def test_cluster_mode_ends_soon_after_the_last_results(tmp_path, fake_slurm, pauses, monkeypatch):
    """(clusterModeEndsSoonAfterTheLastResults) the results come during the second second"""
    fns = small_tiles(tmp_path / "data", 2)

    def pause(t):
        pauses.append(t)
        if len(pauses) == 2:
            for f in fns:
                Path(dsr_of(f)).touch()

    monkeypatch.setattr(jfiles, "_pause", pause)
    cluster(dp(tmp_path / "data"), tmp_path / "logs", max_trial_num=2)
    assert fake_slurm.call_count("sbatch") == 2, "A job was submitted again."
    wait_pauses(pauses, 2)


@POSIX
def test_cluster_mode_does_not_wait_for_steps_given_up(tmp_path, fake_slurm, pauses, monkeypatch):
    """(clusterModeDoesNotWaitForStepsGivenUp) tile 1's job is gone at the second round, tile 2's
    runs, and its result comes during the first second of the second wait"""
    fns = small_tiles(tmp_path / "data", 2)
    fake_slurm.set_job_states("1001_2", ["R"])

    def pause(t):
        pauses.append(t)
        if len(pauses) == 4:
            Path(dsr_of(fns[1])).touch()

    monkeypatch.setattr(jfiles, "_pause", pause)
    cluster(dp(tmp_path / "data"), tmp_path / "logs", max_trial_num=1)
    assert fake_slurm.call_count("sbatch") == 2
    wait_pauses(pauses, 4)


def _claim(logs: Path, i: int, job: str, kind: str | None = None) -> None:
    for c in logs.glob(f"{single.POOL_PREFIX}*/claims"):
        if kind is not None and kind not in (c.parent / "tasks.ndjson").read_text():
            continue
        try:
            os.symlink(f"{job}:othernode:5:1", c / f"t{i}")
        except FileExistsError:
            pass


@LINUX
@POSIX
def test_last_try_waits_for_a_task_runner_that_has_the_task(tmp_path, fake_slurm, monkeypatch):
    """(lastTryWaitsForATaskRunnerThatHasTheTask) tile 2's job runs tile 3's task too"""
    fns = small_tiles(tmp_path / "data", 3)
    logs = tmp_path / "logs"
    fake_slurm.set_job_states("1000_1", ["R", "done"], [dsr_of(fns[0])])
    fake_slurm.set_job_states("1001_2", ["R", "R", "R", "R", "R", "done"], [dsr_of(fns[1])])
    monkeypatch.setattr(jfiles, "_pause", lambda t: _claim(logs, 2, "1001_2"))
    cluster(dp(tmp_path / "data"), logs, max_trial_num=1)
    assert fake_slurm.call_count("sbatch") == 3, "Tile 3 was submitted again."
    checks = [c for c in fake_slurm.history() if c.startswith("squeue") and "1001_2" in c]
    assert len(checks) >= 6, "The pipeline did not wait for the job that had tile 3."
    assert not list(logs.glob(f"{single.POOL_PREFIX}*")), "The pool is still there."


@LINUX
@POSIX
def test_stitching_last_try_waits_for_a_task_runner_that_has_the_task(
    tmp_path, fake_slurm, monkeypatch
):
    """(stitchingLastTryWaitsForATaskRunnerThatHasTheTask) the second dataset's stitching job
    runs the third's stitching task too"""
    paths, csvs = [], []
    for d in range(3):
        data = tmp_path / f"d{d}"
        tiles = [{"im": np.zeros(SMALL, np.uint16), "idx": (0, 0, 0), "xyz": (0, 0, 0)}]
        _, csv = write_stitch_tiles(dp(data), tiles)
        paths.append(dp(data))
        csvs.append(csv)
    logs = tmp_path / "logs"
    fsn = STITCH.format(it=0, cam="A")
    for d in range(3):
        fake_slurm.set_job_states(
            f"{1000 + 2 * d}_{d + 1}", ["R", "done"],
            [f"{paths[d]}DSR/{fsn}_000x_000y_000z_0000t.tif"],
        )  # fmt: skip
    fake_slurm.set_job_states("1001_1", ["R", "done"], [f"{paths[0]}matlab_stitch/{fsn}.zarr"])
    fake_slurm.set_job_states(
        "1003_2", ["R"] * 5 + ["done"], [f"{paths[1]}matlab_stitch/{fsn}.zarr"]
    )
    monkeypatch.setattr(jfiles, "_pause", lambda t: _claim(logs, 2, "1003_2", "stitch_dataset"))
    cluster(paths, logs, stitch=True, image_list_fullpaths=csvs, max_trial_num=1)
    assert fake_slurm.call_count("sbatch") == 6, "A job was submitted again."
    checks = [c for c in fake_slurm.history() if c.startswith("squeue") and "1003_2" in c]
    assert len(checks) >= 6, "The pipeline did not wait for the job that had the third stitching."


@POSIX
def test_cluster_mode_sees_results_other_nodes_just_made(tmp_path, fake_slurm, monkeypatch, pauses):
    """(clusterModeSeesResultsOtherNodesJustMade) batch_file_exist sees them: no job"""
    small_tiles(tmp_path / "data", 1)
    monkeypatch.setattr(jfiles, "batch_file_exist", lambda paths, *a, **k: [True] * len(paths))
    cluster(dp(tmp_path / "data"), tmp_path / "logs", max_trial_num=2)
    assert fake_slurm.call_count("sbatch") == 0, "A deskew job was submitted for a finished result."


@pytest.mark.slow
def test_deskew_rotate_and_stitch_multiple_datasets(tmp_path):
    """(deskewRotateAndStitchMultipleDatasets) two datasets, an image list each: the stitched
    DSR tiles equal the DSR of the whole volume (with edge_artifacts 0; the deskew's uint16 sums
    depend on the y lines' lengths, so the tiles' and the volume's y sizes are multiples of 16,
    as in MATLAB's test)"""
    from petakit5d.deskew_rotate import deskew_rotate_volume

    paths, csvs, want = [], [], []
    for d in range(2):
        raw = raw_volume(seed=3 + d, shape=(40, 80, 64))
        want.append(deskew_rotate_volume(raw, SKEW, DZ, PX, reverse=True, save_16bit=True))
        tiles = cut_tiles(raw, [(0, 0, 0), (0, 32, 0)], (40, 48, 64), (PX * 2, PX, PX))
        data, csv = dp(tmp_path / f"ds{d}"), write_stitch_tiles(dp(tmp_path / f"ds{d}"), tiles)[1]
        paths.append(data)
        csvs.append(csv)
    run(paths, stitch=True, image_list_fullpaths=csvs, axis_order="-x,y,z", edge_artifacts=0)
    for d in range(2):
        fn = stitched(paths[d])
        assert os.path.isdir(fn), f"Stitched result {fn} is missing."
        out = read_zarr(fn)
        sz = want[d].shape
        assert out.shape == tuple(s + 2 for s in sz)
        same(out[: sz[0], : sz[1], : sz[2]], want[d])


@pytest.mark.slow
def test_local_stitching_finishes_without_waiting(tmp_path, monkeypatch):
    """(localStitchingFinishesWithoutWaiting) no wait of 30 s after the stitching"""
    data, csv = two_tiles(tmp_path)
    calls = []
    monkeypatch.setattr(jfiles, "_pause", lambda t: calls.append(t))
    run(data, stitch=True, image_list_fullpaths=[csv], axis_order="-x,y,z")
    assert os.path.isdir(stitched(data)), "The stitched result is missing."
    assert not any(t >= 30 for t in calls), f"The pipeline waited {calls} s."


def test_local_stitching_names_no_volume_still_to_come(tmp_path, monkeypatch, capsys):
    """(local mode) the stitching is called after each file's deskew, the other volumes' tiles
    still to come: they are not reported as results not made"""
    data, raw = dp(tmp_path / "data"), raw_volume()
    for it in range(3):
        _, csv = write_stitch_tiles(data, tiles_of(raw), iter=it)
    monkeypatch.setattr(jfiles, "_pause", lambda t: None)
    run(data, stitch=True, image_list_fullpaths=[csv], axis_order="-x,y,z")
    assert all(os.path.isdir(stitched(data, it)) for it in range(3)), "A result is missing."
    assert "not made" not in capsys.readouterr().out


def _stitch_args(csv, n):
    return {"stitch": True, "image_list_fullpaths": [csv], "max_trial_num": n}


@POSIX
def test_cluster_mode_waits_for_the_last_stitching_try(tmp_path, fake_slurm, monkeypatch):
    """(clusterModeWaitsForTheLastStitchingTry) checked until it ends, not submitted again"""
    data, csv = two_tiles(tmp_path)
    fake_slurm.set_job_states("1002_1", ["PD", "R", "R", "R", "done"])
    monkeypatch.setattr(jfiles, "_pause", lambda t: None)
    cluster(data, tmp_path / "logs", **_stitch_args(csv, 1))
    assert fake_slurm.call_count("sbatch") == 3, "A last try was submitted again."
    checks = [c for c in fake_slurm.history() if c.startswith("squeue") and "1002_1" in c]
    assert len(checks) >= 5, "The stitching job was not checked until it ended."


STITCH_FUNC = A.TASK_FUNCS["XR_matlab_stitching_wrapper"]


@POSIX
def test_cluster_mode_submits_stitching_after_the_deskew_jobs(
    tmp_path, fake_slurm, monkeypatch, submitted
):
    """(clusterModeSubmitsStitchingAfterTheDeskewJobs)"""
    data, csv = two_tiles(tmp_path)
    monkeypatch.setattr(jfiles, "_pause", lambda t: None)
    cluster(data, tmp_path / "logs", **_stitch_args(csv, 1))
    funcs = [r["func"] for r in submitted]
    assert len(funcs) == 3
    assert [i for i, f in enumerate(funcs) if f == STITCH_FUNC] == [2], (
        "The stitching job was not submitted after the deskew jobs."
    )
    # (the stitching job streams only when the pipeline does)
    assert submitted[2]["kwargs"]["streaming"] is False
    assert submitted[2]["kwargs"]["parse_cluster"] is True


@POSIX
def test_jobs_ask_for_matlabs_memory(tmp_path, fake_slurm, monkeypatch):
    """the combined deskew: size / 2^30 * 2 * (7 + 3 / prod(resample) + 8 * tries) GB; the
    separate one XR_estimateComputingMemory's; the stitching size / 2^30 * 2 * 20 (2 for MIP
    stitching); the stitching job's array index is the dataset's first file's"""
    from petakit5d.tools.memory_estimate import estimate_computing_memory

    data, csv = two_tiles(tmp_path)
    calls = []
    real = single.submit_single_job

    def spy(task, job_id, task_id, **kw):
        calls.append((task.func, task_id, kw["mem_allocate"], kw["cpus_per_task"]))
        return real(task, job_id, task_id, **kw)

    monkeypatch.setattr(single, "submit_single_job", spy)
    monkeypatch.setattr(jfiles, "_pause", lambda t: None)
    cluster(data, tmp_path / "logs", **_stitch_args(csv, 2), resample_factor=(2, 1, 1))
    gb = float(np.prod((RAW[0], TILE_Y, RAW[2]))) * 2 / 2**30
    deskew = [c for c in calls if c[0] != STITCH_FUNC]
    stitch = [c for c in calls if c[0] == STITCH_FUNC]
    assert [c[1] for c in deskew] == [1, 2, 1, 2]
    assert [c[2] for c in deskew] == pytest.approx([gb * 2 * 8.5] * 2 + [gb * 2 * 16.5] * 2)
    assert [c[1] for c in stitch] == [1, 1]
    assert [c[2] for c in stitch] == pytest.approx([gb * 2 * 20] * 2)
    assert all(c[3] == 4 for c in calls)
    calls.clear()
    cluster(data, tmp_path / "logs2", max_trial_num=1, dsr_combined=False, overwrite=True)
    est = float(estimate_computing_memory(tile_fn(data), ("deskew",))[0][0])
    assert [c[2] for c in calls] == pytest.approx([est, est])


@POSIX
def test_cluster_mode_submits_stitching_when_tiles_were_deskewed_before(
    tmp_path, fake_slurm, monkeypatch, submitted
):
    """(clusterModeSubmitsStitchingWhenTilesWereDeskewedBefore)"""
    data, csv = two_tiles(tmp_path)
    os.makedirs(f"{data}DSR")
    Path(dsr_of(tile_fn(data))).touch()
    monkeypatch.setattr(jfiles, "_pause", lambda t: None)
    cluster(data, tmp_path / "logs", **_stitch_args(csv, 1))
    funcs = [r["func"] for r in submitted]
    assert len(funcs) == 2 and funcs[1] == STITCH_FUNC


@POSIX
def test_cluster_mode_looks_for_the_stitched_result_each_second(
    tmp_path, fake_slurm, monkeypatch, pauses
):
    """(clusterModeLooksForTheStitchedResultEachSecond) its temporary folder comes during the
    second second (it doesn't count), the result during the third"""
    data, csv = two_tiles(tmp_path)
    os.makedirs(f"{data}DSR")
    for y in (0, 1):
        Path(dsr_of(tile_fn(data, yi=y))).touch()
    fn = stitched(data)

    def pause(t):
        pauses.append(t)
        if len(pauses) == 2:
            os.mkdir(fn + "_1234")
        if len(pauses) == 3:
            os.mkdir(fn)

    monkeypatch.setattr(jfiles, "_pause", pause)
    cluster(data, tmp_path / "logs", **_stitch_args(csv, 1))
    assert fake_slurm.call_count("sbatch") == 1
    wait_pauses(pauses, 3)


def _age_then_back(marker: str, ages: list[float], stop: bool = False) -> None:
    """the marker's age in s (NaN: none), then 5 minutes added to it (recordAndAgeFile)"""
    if os.path.exists(marker):
        ages.append(time.time() - os.path.getmtime(marker))
        old = time.time() - 300
        os.utime(marker, (old, old))
    else:
        ages.append(float("nan"))
    if stop:
        raise KeyboardInterrupt("Stopped by the test.")


@POSIX
def test_cluster_mode_tells_stitching_that_tiles_are_coming(tmp_path, fake_slurm, monkeypatch):
    """(clusterModeTellsStitchingThatTilesAreComing) the marker is kept (and written again once
    a minute old) while deskew jobs are pending or running, removed after and at the end"""
    data, csv = two_tiles(tmp_path)
    marker = f"{data}DSR/deskew_in_progress.tmp"
    fake_slurm.set_job_states("1002_1", ["R"] * 6 + ["done"])
    ages: list[float] = []
    monkeypatch.setattr(jfiles, "wait_for_files", lambda g, t: _age_then_back(marker, ages))
    cluster(data, tmp_path / "logs", **_stitch_args(csv, 2))
    assert len(ages) >= 4
    assert all(a < 60 for a in ages[:3]), f"The marker was missing or not written again: {ages}"
    assert all(np.isnan(ages[3:])), f"The marker was kept after the deskew tries: {ages}"
    assert not os.path.exists(marker), "The marker was left after the run."


@POSIX
def test_deskew_marker_is_removed_when_the_pipeline_stops(tmp_path, fake_slurm, monkeypatch):
    """(deskewMarkerIsRemovedWhenThePipelineStops) an error (or Ctrl-C) leaves no marker"""
    data, csv = two_tiles(tmp_path)
    marker = f"{data}DSR/deskew_in_progress.tmp"
    ages: list[float] = []
    monkeypatch.setattr(jfiles, "_pause", lambda t: _age_then_back(marker, ages, True))
    with pytest.raises(KeyboardInterrupt):
        cluster(data, tmp_path / "logs", **_stitch_args(csv, 2))
    assert ages and ages[0] < 60, "There was no marker while the deskew jobs were pending."
    assert not os.path.exists(marker), "The marker was left after the pipeline stopped."


# -- streaming --------------------------------------------------------------------------------


def _age(fn: str, minutes: float) -> None:
    t = time.time() - minutes * 60
    os.utime(fn, (t, t))


def test_streaming_leaves_out_recent_files_with_their_sizes(tmp_path):
    """(streamingLeavesOutRecentFilesWithTheirSizes) files changed in the last min_modify_time
    minutes are left for later, their sizes too"""
    from petakit5d.pipeline.filenames import parse_dataset_filenames

    data = tmp_path / "data"
    data.mkdir()
    fns = [tile_fn(data, yi=y) for y in range(3)]
    for fn, depth in zip(fns, (16, 20, 24), strict=True):
        synth.write_tiff(fn, np.zeros((depth, 16, 16), np.uint16))
    args = ([dp(data)], ["CamA_ch0"], False, False, False, [])
    every = parse_dataset_filenames(*args, False, 1, False)
    p = parse_dataset_filenames(*args, True, 1, False)
    assert p.fnames == [] and p.gfnames == [] and len(p.partialvols) == 0
    assert len(p.data_sizes) == 0, "The sizes of the files left out stayed in the list."
    _age(fns[2], 5)
    p = parse_dataset_filenames(*args, True, 1, False)
    name = os.path.basename(fns[2])
    assert p.fnames == [name]
    assert p.gfnames == [[name]], "The file got the group of another file."
    assert len(p.partialvols) == 1
    assert list(p.data_sizes) == [every.data_sizes[2]], "The file got the size of another file."


def test_streaming_processes_new_files(tmp_path, monkeypatch):
    """(streamingProcessesNewFiles) a file that arrives during the run (at the first wait) is
    processed"""
    data, stage = tmp_path / "data", tmp_path / "stage"
    data.mkdir()
    stage.mkdir()
    raw = raw_volume()
    synth.write_tiff(tile_fn(data), raw)
    staged, new = tile_fn(stage, yi=1), tile_fn(data, yi=1)
    synth.write_tiff(staged, raw)
    _age(tile_fn(data), 5)
    _age(staged, 5)
    calls = []

    def pause(t):
        calls.append(t)
        if os.path.exists(staged):
            shutil.move(staged, new)

    monkeypatch.setattr(jfiles, "_pause", pause)
    monkeypatch.setattr(A, "_minutes", _clock_of(calls))
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + sum(calls))
    run(dp(data), streaming=True, max_modify_time=1, max_wait_loop_num=2)
    assert os.path.isfile(dsr_of(new)), "The new file was not processed."
    assert os.path.isfile(dsr_of(tile_fn(data)))
    # (moved in with its old time, it is taken a minute after the look that found it, which
    # followed the first wait, parity row PL2; max_modify_time later the run ends, PL1)
    assert calls == [30] * 5, calls


@POSIX
@pytest.mark.slow
def test_local_run_submits_no_stitching_jobs(tmp_path, fake_slurm):
    """(localRunSubmitsNoStitchingJobs) the stitching gets parse_cluster False"""
    data, csv = two_tiles(tmp_path)
    run(data, stitch=True, image_list_fullpaths=[csv], axis_order="-x,y,z")
    assert fake_slurm.call_count("sbatch") == 0, "The local run submitted Slurm jobs."
    assert os.path.isdir(stitched(data)), "The stitched result is missing."


# -- the function strings, their values and MATLAB's quirks -----------------------------------


@pytest.fixture
def strings(monkeypatch):
    """the function strings the pipeline runs here, in order (and runs them)"""
    out: list[str] = []
    real = A._State._run_here

    def spy(self, func_str):
        out.append(func_str)
        return real(self, func_str)

    monkeypatch.setattr(A._State, "_run_here", spy)
    return out


def test_two_value_max_offset_reaches_the_stitching_as_x_and_y(tmp_path, strings):
    """(f7e6b71) xy_max_offset (y, x) is MATLAB's [x, y] in the stitching string (two values
    garbled it before); the stitching reads it back as (y, x)"""
    data, csv = two_tiles(tmp_path)
    run(data, stitch=True, image_list_fullpaths=[csv], axis_order="-x,y,z", xy_max_offset=(2, 10))
    st = [s for s in strings if s.startswith("XR_matlab_stitching_wrapper(")]
    assert st and all("'xyMaxOffset',[10.0000000000,2.0000000000]," in s for s in st)
    assert list(A.task_of(st[0]).record()["kwargs"]["xy_max_offset"]) == [2, 10]


def test_values_reach_the_steps_as_matlab_formats_them(tmp_path, strings):
    """%.20d of the pixel size, z step and angle, mat2str of the box and of the deskew's [x y z]
    resample factor, %.10d of the stitching's [y x z] (MATLAB's 0000000001 for 1); the stitching
    of a local run gets one try"""
    data, csv = two_tiles(tmp_path)
    run(data, stitch=True, image_list_fullpaths=[csv], axis_order="-x,y,z",
        resample_factor=(1, 1, 1.5), max_trial_num=3)  # fmt: skip
    deskew = [s for s in strings if s.startswith("XR_deskewRotateFrame(")]
    stitch = [s for s in strings if s.startswith("XR_matlab_stitching_wrapper(")]
    assert len(deskew) == 2 and stitch
    assert ",1.07999999999999998779e-01,2.99999999999999988898e-01,'skewAngle'," in deskew[0]
    assert "3.24500000000000028422e+01" in deskew[0]
    assert "'resampleFactor',[[1.5,1,1]]" in deskew[0] and "'inputBbox',[]" in deskew[0]
    s = stitch[0]
    assert "'resampleFactor',[0000000001,1.5000000000e+00,0000000001,]" in s
    assert "'maxTrialNum',1," in s
    assert "'ResultDir','matlab_stitch'" in s and "'ProcessedDirStr','DSR'" in s
    assert "'resampleType','isotropic'" in s and "'stitchMIP',[]" in s
    # read back: the deskew's [x y z] factor is (z, y, x) (1, 1, 1.5), and so is the stitching's
    # (AutomaticProcessingTest/stitchingGetsTheResampleFactorInItsAxisOrder; until e3fbccc the
    # stitching read the deskew's text as [y x z]: its y factor was the deskew's x factor)
    d = A.task_of(deskew[0]).kwargs
    assert d["xy_pixel_size"] == PX and d["dz"] == DZ and d["skew_angle"] == SKEW
    assert tuple(d["resample_factor"]) == (1, 1, 1.5)
    k = A.task_of(s).kwargs
    assert tuple(k["resample_factor"]) == (1, 1, 1.5)
    assert k["result_dir_name"] == "matlab_stitch" and k["processed_dir_str"] == "DSR"


def tiles_at(root: Path, px: float, dz: float, flipped=(), dy: int = 20) -> tuple[str, str]:
    """two tiles apart in y and x (``dy`` and 6 voxels of ``px``) and their image list, each with
    a setting file (a negative interval for the ``flipped`` ones)"""
    data = root / "data"
    raw = raw_volume(shape=(24, dy + TILE_Y, 46))
    tiles = cut_tiles(raw, [(0, 0, 0), (0, dy, 6)], (24, TILE_Y, 40), (dz, px, px))
    names, csv = write_stitch_tiles(dp(data), tiles)
    for k, name in enumerate(names):
        step = -dz if k in flipped else dz
        (data / f"{name}_Settings.txt").write_text(
            "x\nX Stage Offset, Interval (um), # of Pixels for Excitation (0) :"
            f"\t0\t{step}\t101\nx\n"
        )
    return dp(data), csv


def stitch_directly(data: str, csv: str, it: int = 0, **kw) -> np.ndarray:
    """the pipeline's stitching of the deskewed tiles, called by itself; time point ``it``"""
    from petakit5d.stitch import stitch_dataset

    stitch_dataset(data, csv, result_dir_name="direct", processed_dir_str="DSR", dsr=True,
                   channel_patterns=("CamA_ch0",), reverse=True, resample_type="isotropic",
                   axis_order="-x,y,z", blend_method="none", xcorr_shift=False, edge_artifacts=2,
                   parse_cluster=False, **kw)  # fmt: skip
    return read_zarr(stitched(data, it, folder="direct"))


@pytest.mark.parametrize("dz, angle", [(0.5, 32.45), (0.3, 31.5)])
@pytest.mark.parametrize("px", [0.0855, 0.108, 0.216])
def test_the_stitching_gets_the_pixel_size_the_z_step_and_the_angle(tmp_path, px, dz, angle):
    """(parity row PL4) the stitched volume is the one of a stitch_dataset call with the same
    values, also with a flipped tile, whose place depends on the angle; MATLAB leaves the values
    out, so that its tiles are placed with 0.108 um, and its volume is that of a call with the
    defaults"""
    data, csv = tiles_at(tmp_path, px, dz, flipped=(1,))
    run(data, xy_pixel_size=px, dz=dz, skew_angle=angle, stitch=True, image_list_fullpaths=[csv],
        axis_order="-x,y,z", parse_setting_file=True)  # fmt: skip
    got = read_zarr(stitched(data))
    values = {"xy_pixel_size": px, "dz": dz, "skew_angle": angle}
    same(got, stitch_directly(data, csv, parse_setting_file=True, **values))
    pr = json.loads(Path(f"{data}matlab_stitch/parameters.json").read_text())
    assert (pr["xyPixelSize"], pr["dz"], pr["skewAngle"]) == (px, dz, angle)
    assert os.path.isfile(f"{data}matlab_stitch/px{px:.5g}_py{px:.5g}_pz{px:.5g}")
    shutil.rmtree(f"{data}direct")
    old = stitch_directly(data, csv, parse_setting_file=True)  # MATLAB's
    if (px, dz, angle) == (0.108, 0.5, 32.45):
        same(got, old)
    else:
        assert got.shape != old.shape or not np.array_equal(got, old)


def settings_of(data: str) -> list[Path]:
    return sorted(Path(data).glob("*_Settings.txt"))


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("flipped", [(), (0, 1)], ids=["forward", "back"])
@pytest.mark.parametrize("which", [0, 1])
def test_a_tile_without_its_setting_file_has_its_place(tmp_path, flip, flipped, which):
    """(parity row PL8) the volume is the one with all setting files; the deskew took the tile's
    direction from flip_zstack and the stitching took it as not flipped, so that it was up to 69
    pixels off, or had its slices in the wrong order"""
    data, csv = tiles_at(tmp_path, 0.108, 0.3, flipped=flipped)
    kw = {"dz": 0.3, "stitch": True, "image_list_fullpaths": [csv], "axis_order": "-x,y,z",
          "parse_setting_file": True, "flip_zstack": flip}  # fmt: skip
    run(data, **kw)
    want = read_zarr(stitched(data))
    fn = settings_of(data)[which]
    fn.unlink()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        run(data, overwrite=True, **kw)
    same(read_zarr(stitched(data)), want)
    said = [str(x.message) for x in w if "etting file" in str(x.message)]
    assert len(said) == 1 and fn.name.replace("_Settings.txt", ".tif") in said[0], said


def test_tiles_without_any_setting_file_go_by_flip_zstack(tmp_path):
    """(parity row PL8) none there, or the others differ: deskew and stitching both take the
    call's flip_zstack"""
    data, csv = tiles_at(tmp_path, 0.108, 0.3)
    kw = {"dz": 0.3, "stitch": True, "image_list_fullpaths": [csv], "axis_order": "-x,y,z"}
    for flip in (False, True):
        for fn in settings_of(data):
            fn.unlink()
        run(data, overwrite=True, flip_zstack=flip, **kw)
        want = read_zarr(stitched(data))
        run(data, overwrite=True, flip_zstack=flip, parse_setting_file=True, **kw)
        same(read_zarr(stitched(data)), want)


def test_the_stitching_gets_flip_zstack_with_the_setting_files_only(tmp_path, strings):
    """(the string is MATLAB's in all other calls)"""
    data, csv = tiles_at(tmp_path, 0.108, 0.3)
    for flip in (False, True):
        for parse in (False, True):
            strings.clear()
            run(data, dz=0.3, stitch=True, image_list_fullpaths=[csv], flip_zstack=flip,
                parse_setting_file=parse, overwrite=True)  # fmt: skip
            s = [x for x in strings if x.startswith("XR_matlab_stitching_wrapper")]
            assert s and all(("'flipZstack',true)" in x) == (flip and parse) for x in s)
            assert flip and parse or not any("flipZstack" in x for x in s)


@pytest.mark.parametrize("save", [None, True, False])
def test_save_processed_tiles_reaches_the_stitching(tmp_path, strings, save):
    """(Python-only, parity row ST9: MATLAB's string where it isn't given)"""
    data, csv = two_tiles(tmp_path)
    run(data, stitch=True, image_list_fullpaths=[csv], axis_order="-x,y,z", edge_artifacts=0,
        save_zarr=True, save_processed_tiles=save)  # fmt: skip
    st = [s for s in strings if s.startswith("XR_matlab_stitching_wrapper(")]
    assert st
    for s in st:
        assert ("saveProcessedTiles" in s) == (save is not None)
        got = A.task_of(s).record()["kwargs"].get("save_processed_tiles")
        assert got is save or got == save is not None
    assert os.path.isdir(stitched(data))


def test_a_streaming_run_names_a_tile_whose_direction_became_known_too_late(tmp_path, monkeypatch):
    """(parity row PL8) the first tile has no setting file and is deskewed as flip_zstack says; the
    second one comes later, and says otherwise"""
    acq = _Acquisition(monkeypatch)
    data = tmp_path / "data"
    fns = [tile_fn(data, yi=y) for y in range(3)]
    for fn, t in zip(fns, (-5, 4, 6), strict=True):
        acq.add(t, fn)
    data.mkdir()
    for fn in fns[1:]:
        Path(fn[:-4] + "_Settings.txt").write_text(
            "x\nX Stage Offset, Interval (um), # of Pixels for Excitation (0) :\t0\t-0.3\t101\nx\n"
        )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        acq.run(dp(data), parse_setting_file=True, dz=0.3)
    said = [str(x.message) for x in w if os.path.basename(fns[0]) in str(x.message)]
    assert len(said) == 2 and "flip_zstack" in said[0] and "overwrite" in said[1], said


class _SettingWritten:
    """tiles of a run on ``_Acquisition``'s clock, 5 minutes old; the setting files of the tiles
    ``which`` are empty until ``ready`` minutes from the start (None: for ever; ``again``: written
    again at every pause), and no result ``dsr`` of theirs is made before"""

    def __init__(self, monkeypatch, data, which, ready, again=False):
        self.acq = _Acquisition(monkeypatch)
        texts = {p: p.read_text() for p in [settings_of(data)[k] for k in which]}
        for p in texts:
            p.write_text("")
        old = time.time() - 300
        for p in Path(data).glob("*.tif"):
            os.utime(p, (old, old))
        self.dsr = [dsr_of(str(p).replace("_Settings.txt", ".tif")) for p in texts]
        pause = self.acq._pause

        def paused(seconds):
            if ready is None or self.acq.t < ready:
                assert not any(map(os.path.exists, self.dsr))
            pause(seconds)
            if ready is not None and self.acq.t >= ready:
                for p, text in texts.items():
                    p.write_text(text)
            elif again:
                for p in texts:
                    p.write_text("x" * len(self.acq.pauses))
                    os.utime(p, (time.time(),) * 2)

        monkeypatch.setattr(jfiles, "_pause", paused)


SCANNED = {"dz": 0.3, "stitch": True, "axis_order": "-x,y,z", "parse_setting_file": True}


@pytest.mark.parametrize("which", [(1,), (0, 1)], ids=["one", "both"])
@pytest.mark.parametrize("flipped", [0, 1], ids=["forward", "back"])
@pytest.mark.parametrize("limits", [{}, {"max_modify_time": 1, "max_wait_loop_num": 1}],
                         ids=["defaults", "short"])  # fmt: skip
def test_a_tile_waits_while_its_setting_file_is_written(
    tmp_path, monkeypatch, limits, flipped, which
):
    """(streaming, parity row PL8) no result of it is made before, the run doesn't end (with the
    short limits it would after the first look), and its direction is its file's, the opposite
    of the other tile's; the volume waits for it. The run ended with MATLAB:badsubscript"""
    data, csv = tiles_at(tmp_path, 0.108, 0.3, flipped=(1,) if flipped else (0,))
    kw = {**SCANNED, "image_list_fullpaths": [csv]}
    run(data, **kw)
    tiles = sorted(Path(data, "DSR").glob("*.tif"))
    want = [read_tiff(str(p)) for p in tiles] + [read_zarr(stitched(data))]
    shutil.rmtree(Path(data, "DSR"))
    shutil.rmtree(Path(data, "matlab_stitch"))
    w = _SettingWritten(monkeypatch, data, which, ready=1.5)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        w.acq.run(data, **kw, **limits)
    for p, x in zip(tiles, want[:2], strict=True):
        same(read_tiff(str(p)), x)
    same(read_zarr(stitched(data)), want[2])
    said = [str(x.message) for x in record]
    assert not [x for x in said if "etting file" in x], said


@pytest.mark.parametrize("ready", [1.5, None], ids=["written", "never"])
def test_a_setting_file_that_stays_unreadable_ends_the_run_after_two_minutes(
    tmp_path, monkeypatch, ready
):
    """with MATLAB's error, as before; the other tile is processed by then"""
    from petakit5d.pipeline import MatlabError

    data, _ = tiles_at(tmp_path, 0.108, 0.3, flipped=(0,))
    w = _SettingWritten(monkeypatch, data, (1,), ready=ready)
    kw = {"dz": 0.3, "parse_setting_file": True}
    if ready is None:
        with pytest.raises(MatlabError, match="Index exceeds") as e:
            w.acq.run(data, **kw)
        assert e.value.identifier == "MATLAB:badsubscript" and 1.5 <= w.acq.t <= 2.5
        assert settings_of(data)[1].name in str(e.value)
    else:
        w.acq.run(data, **kw)
    assert os.path.isfile(w.dsr[0]) == (ready is not None)
    assert os.path.isfile(dsr_of(str(settings_of(data)[0]).replace("_Settings.txt", ".tif")))


def test_a_setting_file_that_keeps_changing_is_named_once(tmp_path, monkeypatch):
    """(parity rows PL2 and PL8) after 20 minutes, 10 times those it must stay the same, as an image
    is; the run goes on waiting, and processes the tiles once the files can be read"""
    data, _ = tiles_at(tmp_path, 0.108, 0.3)
    w = _SettingWritten(monkeypatch, data, (0, 1), ready=30, again=True)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        w.acq.run(data, dz=0.3, parse_setting_file=True)
    held = [str(x.message) for x in record
            if getattr(x.message, "identifier", "") == "petakit5d:jobs:fileHeldBack"]  # fmt: skip
    assert len(held) == 1 and all(p.name in held[0] for p in settings_of(data)), held
    assert (
        re.search("for 2[0-2] minutes", held[0]) and "until its setting file can be read" in held[0]
    )
    assert w.acq.t >= 30 and all(map(os.path.isfile, w.dsr))


@pytest.mark.parametrize("ready", [0, 1], ids=["at once", "after a wait"])
def test_a_setting_file_no_image_waits_for_is_not_named(tmp_path, monkeypatch, ready):
    """it was read, and changes for more than 20 minutes afterwards, in a way that can't be parsed:
    the warning said that it was held back and that the run did not end before"""
    data, _ = tiles_at(tmp_path, 0.108, 0.3)
    w = _SettingWritten(monkeypatch, data, (1,) if ready else (), ready=ready)
    for p in Path(data).glob("*.tif"):
        os.utime(p, (time.time() - 90,) * 2)  # (the run goes on until they are 40 minutes old)
    setting, pause = settings_of(data)[1], jfiles._pause

    def paused(seconds):
        pause(seconds)
        if w.acq.t >= ready + 1:
            setting.write_text("x" * len(w.acq.pauses))
            os.utime(setting, (time.time(),) * 2)

    monkeypatch.setattr(jfiles, "_pause", paused)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        w.acq.run(data, dz=0.3, parse_setting_file=True, max_modify_time=40, max_wait_loop_num=1)
    assert w.acq.t >= 30 and len(list(Path(data, "DSR").glob("*.tif"))) == 2
    assert [x for x in record if "held back" in str(x.message)] == []


def test_a_tile_without_a_setting_file_waits_for_its_neighbours(tmp_path, monkeypatch):
    """(streaming, parity row PL8) while that is still being written: the tile was deskewed as
    flip_zstack says, the wrong way, and the volume was wrong"""
    data, csv = tiles_at(tmp_path, 0.108, 0.3, flipped=(0, 1))
    kw = {**SCANNED, "image_list_fullpaths": [csv]}
    run(data, **kw)
    tiles = sorted(Path(data, "DSR").glob("*.tif"))
    want = [read_tiff(str(p)) for p in tiles] + [read_zarr(stitched(data))]
    shutil.rmtree(Path(data, "DSR"))
    shutil.rmtree(Path(data, "matlab_stitch"))
    w = _SettingWritten(monkeypatch, data, (1,), ready=1)
    settings_of(data)[0].unlink()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        w.acq.run(data, **kw)
    for p, x in zip(tiles, want[:2], strict=True):
        same(read_tiff(str(p)), x)
    same(read_zarr(stitched(data)), want[2])
    said = [str(x.message) for x in record if "etting file" in str(x.message)]
    assert len(said) == 1 and tiles[0].name in said[0], said
    assert ": flipped, as the other tiles" in said[0]


def test_no_wait_for_a_setting_file_without_streaming(tmp_path, monkeypatch):
    """the pipeline, the deskew and the decon: MATLAB's error at once"""
    from petakit5d.decon import decon_dataset
    from petakit5d.deskew_rotate import deskew_rotate_dataset
    from petakit5d.pipeline import MatlabError

    data, _ = tiles_at(tmp_path, 0.108, 0.3)
    w = _SettingWritten(monkeypatch, data, (1,), ready=None)
    kw = {"parse_setting_file": True, "channel_patterns": ("CamA_ch0",), "parse_cluster": False}
    for call in (
        lambda: run(data, dz=0.3, parse_setting_file=True),
        lambda: deskew_rotate_dataset(data, dz=0.3, **kw),
        lambda: decon_dataset(data, dz=0.3, psf_fullpaths=[str(settings_of(data)[0])], **kw),
    ):
        with pytest.raises(MatlabError, match="Index exceeds") as e:
            call()
        assert e.value.identifier == "MATLAB:badsubscript"
    assert w.acq.pauses == []


@pytest.mark.parametrize("what", ["written", "never", "tile to come", "known", "complete"])
def test_the_pipelines_own_stitching_leaves_a_volume_that_waits(tmp_path, monkeypatch, what):
    """within the pipeline's process: the call returns without a wait and says which tiles wait for
    a setting file, by the pipeline's looks, so that one that stays unreadable is the error after
    two minutes; not where the pipeline has still to deskew a tile. An interval that the pipeline
    knows holds, and without its looks (no streaming) the error comes at once"""
    from petakit5d.pipeline import MatlabError
    from petakit5d.stitch.dataset import caller_names_results, tile_key

    data, csv = tiles_at(tmp_path, 0.108, 0.3, flipped=(0,))
    run(data, dz=0.3, parse_setting_file=True)
    kw = {"parse_setting_file": True}
    want = stitch_directly(data, csv, **kw)
    shutil.rmtree(Path(data, "direct"))
    w = _SettingWritten(monkeypatch, data, (1,), ready=None if what == "never" else 0.1)
    if what == "tile to come":
        os.remove(w.dsr[0])
    elif what == "never":
        # (the file server's clock is ahead: only the looks know how old the file is)
        os.utime(settings_of(data)[1], (time.time() + 36000,) * 2)
    w.dsr = []  # (made before)
    with pytest.raises(MatlabError, match="Index exceeds"):
        stitch_directly(data, csv, **kw)
    tiles = sorted(str(p) for p in Path(data).glob("*.tif"))
    known = {tiles[1]: 0.3} if what == "known" else {}
    with caller_names_results(None if what == "complete" else jfiles.Looks(), known) as call:
        if what == "known":
            same(stitch_directly(data, csv, **kw), want)
        elif what == "complete":
            with pytest.raises(MatlabError, match="Index exceeds"):
                stitch_directly(data, csv, **kw)
        else:
            # (the pipeline's calls have one try)
            with pytest.raises(FileNotFoundError):
                stitch_directly(data, csv, max_trial_num=1, **kw)
        left = {tile_key(p) for p in tiles} if what in ("written", "never") else set()
        assert call.waiting == left and w.acq.pauses == []
        if what == "written":
            call.waiting.clear()
            jfiles._pause(30)
            same(stitch_directly(data, csv, **kw), want)
            assert not call.waiting
        elif what == "never":
            jfiles._pause(130)
            with pytest.raises(MatlabError, match=f"Index exceeds.*{settings_of(data)[1].name}"):
                stitch_directly(data, csv, **kw)


def _break_before_stitching(monkeypatch, path):
    """the setting file can't be read from the call of the pipeline's stitching on"""
    real, wrote = A._State._stitch_string, []

    def broken(self, fd):
        if not wrote:
            wrote.append(path.write_text("x\n"))
        return real(self, fd)

    monkeypatch.setattr(A._State, "_stitch_string", broken)


@pytest.mark.parametrize("streaming", [False, True], ids=["complete", "streaming"])
@pytest.mark.parametrize("tile", ["known", "known-zarr", "unknown"])
def test_a_setting_file_that_breaks_between_the_deskew_and_the_stitching(
    tmp_path, monkeypatch, tile, streaming
):
    """(parity row PL8) the stitching takes the direction that the deskew read, without a wait, also
    where the deskewed tiles, and so the image list's rows, are zarr. Of a tile that had no setting
    file before it can't: MATLAB's error, at once without streaming (it took two minutes), and while
    streaming once the file has stayed the same for two minutes"""
    from petakit5d.pipeline import MatlabError

    data, csv = tiles_at(tmp_path, 0.108, 0.3, flipped=(0, 1))
    known = tile.startswith("known")
    kw = {**SCANNED, "image_list_fullpaths": [csv], "save_zarr": tile == "known-zarr"}
    run(data, **kw)
    want = read_zarr(stitched(data))
    acq = _Acquisition(monkeypatch)
    for p in Path(data).glob("*.tif"):
        _age(p, 5)
    broken = settings_of(data)[1]
    if not known:
        broken.unlink()
    _break_before_stitching(monkeypatch, broken)
    call = acq.run if streaming else run
    if known:
        call(data, overwrite=True, **kw)
        same(read_zarr(stitched(data)), want)
        # (while streaming the run waits for files that may still come)
        assert streaming or acq.pauses == []
    else:
        with pytest.raises(MatlabError, match="Index exceeds") as e:
            call(data, overwrite=True, **kw)
        assert e.value.identifier == "MATLAB:badsubscript"
        assert 1.9 <= acq.t <= 3 if streaming else acq.pauses == []


@pytest.mark.parametrize("mode", ["all", "primaryFirst"])
def test_the_pipeline_goes_on_while_its_stitching_waits_for_a_setting_file(
    tmp_path, monkeypatch, mode
):
    """(streaming, parity row PL8) the setting file of a deskewed tile comes late and keeps
    changing: the tiles that come meanwhile are deskewed, and stitched unless their volume needs
    the waiting one ('primaryFirst'); the volume is tried once a round, and made once the file can
    be read. The stitching waited by itself, and nothing else was done"""
    data, csv = tiles_at(tmp_path, 0.108, 0.3, flipped=(0, 1))
    lines = Path(csv).read_text().splitlines()
    more = [x.replace("Iter_0000_", "Iter_0001_") for x in lines[1:]]
    Path(csv).write_text("\n".join([*lines, *more]) + "\n")
    first = sorted(Path(data).glob("*.tif"))
    later = [p.with_name(p.name.replace("Iter_0000_", "Iter_0001_")) for p in first]
    for p, q in zip(first, later, strict=True):
        shutil.copy(p, q)
        name = p.name.replace(".tif", "_Settings.txt")
        shutil.copy(p.with_name(name), p.with_name(name.replace("Iter_0000_", "Iter_0001_")))
    kw = {**SCANNED, "image_list_fullpaths": [csv], "xcorr_mode": mode}
    run(data, **kw)
    want = [read_zarr(stitched(data, it)) for it in range(2)]
    shutil.rmtree(Path(data, "DSR"))
    shutil.rmtree(Path(data, "matlab_stitch"))
    acq = _Acquisition(monkeypatch)
    raw = {q: q.read_bytes() for q in later}
    for p, q in zip(first, later, strict=True):
        _age(p, 5)
        q.unlink()
    setting = next(p for p in settings_of(data) if "Iter_0000_" in p.name)
    text = setting.read_text()
    setting.unlink()
    _break_before_stitching(monkeypatch, setting)
    calls, during, ready = [], {}, 8
    real = A._State._run_here

    def counted(self, s):
        calls.append((acq.t, s.startswith("XR_matlab_stitching")))
        real(self, s)

    monkeypatch.setattr(A._State, "_run_here", counted)

    def come():
        for q in raw:
            if acq.t >= 3 and not q.exists():
                q.write_bytes(raw[q])
                os.utime(q, (time.time(),) * 2)
        if setting.exists() and acq.t < ready:
            during[acq.t] = (
                [os.path.isfile(dsr_of(str(q))) for q in raw],
                [os.path.isdir(stitched(data, it)) for it in range(2)],
            )
            setting.write_text("x" * len(acq.pauses))
            os.utime(setting, (time.time(),) * 2)
        elif setting.exists():
            setting.write_text(text)

    acq._come = come
    acq.run(data, **kw)
    # (stitched in the round of its last tile's deskew)
    made = [stitches for tiles, stitches in during.values() if all(tiles)]
    assert len(made) > 3 and made == [[False, mode == "all"]] * len(made), during
    waited = [t for t, stitching in calls if stitching and 5.6 <= t < ready]
    assert len(waited) >= 3 and len(set(waited)) == len(waited), calls
    for it in range(2):
        same(read_zarr(stitched(data, it)), want[it])


def test_a_volume_that_cant_be_made_beside_one_that_waits_is_given_up(
    tmp_path, monkeypatch, capsys
):
    """(streaming, parity rows PL8 and TL1) a tile of the second time point can't be deskewed while
    the first one waits for a setting file: its volume counts its try and is named at the end, the
    first one is made once the file can be read, and pk5d ends with 1"""
    from petakit5d.cli.main import main

    data, csv = tiles_at(tmp_path, 0.108, 0.3)
    lines = Path(csv).read_text().splitlines()
    more = [x.replace("Iter_0000_", "Iter_0001_") for x in lines[1:]]
    Path(csv).write_text("\n".join([*lines, *more]) + "\n")
    for p in sorted(Path(data).glob("Scan_Iter_0000_*")):
        shutil.copy(p, p.with_name(p.name.replace("Iter_0000_", "Iter_0001_")))
    acq = _Acquisition(monkeypatch)
    for p in Path(data).glob("*.tif"):
        _age(p, 5)
    setting = settings_of(data)[1]
    text = setting.read_text()
    setting.unlink()
    _break_before_stitching(monkeypatch, setting)
    bad, tried, real = sorted(Path(data).glob("*.tif"))[-1].name, [], A._State._run_here

    def one_fails(self, s):
        if s.startswith("XR_matlab_stitching"):
            tried.append((acq.t, self.trials[2][1], self.trials[0][1]))
        elif bad in s:
            return
        real(self, s)

    monkeypatch.setattr(A._State, "_run_here", one_fails)

    def come():
        if setting.exists() and acq.t < 4:
            setting.write_text("x" * len(acq.pauses))
            os.utime(setting, (time.time(),) * 2)
        elif setting.exists():
            setting.write_text(text)

    acq._come = come
    kw = {**LOCAL, **SCANNED, "streaming": True, "image_list_fullpaths": [csv],
          "xcorr_mode": "all", "max_trial_num": 1}  # fmt: skip
    argv = [f"--{k.replace('_', '-')}={json.dumps(v)}" for k, v in kw.items()]
    with pytest.warns(single.SingleJobWarning, match="The processing ends: 2 results not made"):
        assert main(["automatic_processing", data, *argv]) == 1
    line = next(x for x in capsys.readouterr().out.splitlines() if "results not made" in x)
    assert line.count("Scan_Iter_0001_") == 2 and "Scan_Iter_0000_" not in line
    # (tries counted when the call began: of the second time point's good tile, of a waiting one)
    assert all(t[1] >= 1 and t[2] == 0 for t in tried if 1 <= t[0] <= 4), tried
    assert max(t[0] for t in tried) >= 4 and os.path.isdir(stitched(data))
    assert not os.path.isdir(stitched(data, 1))


def test_a_volume_left_waiting_is_named_when_its_files_go(tmp_path, monkeypatch, capsys):
    """(streaming, parity rows PL8 and TL1) its raw files are taken away while the stitching waits
    for a setting file: given up as other files that go, and pk5d ends with 1"""
    from petakit5d.cli.main import main

    data, csv = tiles_at(tmp_path, 0.108, 0.3)
    acq = _Acquisition(monkeypatch)
    monkeypatch.setattr(jfiles, "_clock", lambda: acq.t * 60)
    tiles = sorted(Path(data).glob("*.tif"))
    for p in tiles:
        _age(p, 5)
    setting = settings_of(data)[1]
    setting.unlink()
    _break_before_stitching(monkeypatch, setting)

    def come():
        if setting.exists():
            setting.write_text("x" * len(acq.pauses))
            os.utime(setting, (time.time(),) * 2)
        if acq.t >= 3:
            for p in tiles:
                p.unlink(missing_ok=True)

    acq._come = come
    kw = {**LOCAL, **SCANNED, "streaming": True, "image_list_fullpaths": [csv]}
    argv = [f"--{k.replace('_', '-')}={json.dumps(v)}" for k, v in kw.items()]
    with pytest.warns(single.SingleJobWarning, match="The processing ends: 1 result not made"):
        assert main(["automatic_processing", data, *argv]) == 1
    assert "Scan_Iter_0000" in capsys.readouterr().out and not os.path.isdir(stitched(data))


@pytest.mark.parametrize("breaks", [False, True], ids=["readable", "breaks"])
def test_a_volume_without_setting_files_goes_as_a_series_scanned_backwards(
    tmp_path, monkeypatch, breaks
):
    """(parity row PL8) deskew and stitching alike: the volume is the one with all setting files,
    also where one of the other time point's can't be read any more when the stitching starts"""
    data, csv = tiles_at(tmp_path, 0.108, 0.3, flipped=(0, 1))
    first = [Path(p) for p in sorted(str(x) for x in Path(data).glob("*.tif"))]
    lines = Path(csv).read_text().splitlines()
    for p in first:  # (a second time point)
        for q in (p, p.with_name(p.stem + "_Settings.txt")):
            shutil.copy(q, q.with_name(q.name.replace("Iter_0000_", "Iter_0001_")))
    more = [x.replace("Iter_0000_", "Iter_0001_") for x in lines[1:]]
    Path(csv).write_text("\n".join([*lines, *more]) + "\n")
    kw = {"dz": 0.3, "stitch": True, "image_list_fullpaths": [csv], "axis_order": "-x,y,z",
          "parse_setting_file": True}  # fmt: skip
    run(data, **kw)
    want = [read_zarr(stitched(data, it)) for it in range(2)]
    for fn in settings_of(data):
        if "Iter_0001_" in fn.name:
            fn.unlink()
    if breaks:
        _break_before_stitching(monkeypatch, settings_of(data)[0])
    with pytest.warns(UserWarning, match="as the other files of the channel"):
        run(data, overwrite=True, **kw)
    for it in range(2):
        same(read_zarr(stitched(data, it)), want[it])


def test_a_setting_file_that_goes_after_its_tile_is_deskewed_changes_nothing(tmp_path, monkeypatch):
    """(parity row PL8) moved away, or not seen at one look: what it said holds for the run"""
    acq = _Acquisition(monkeypatch)
    data = tmp_path / "data"
    fns = [tile_fn(data, yi=y) for y in range(2)]
    for fn, t in zip(fns, (-5, 6), strict=True):
        acq.add(t, fn)
    data.mkdir()
    sets = [Path(fn[:-4] + "_Settings.txt") for fn in fns]
    for s in sets:
        s.write_text(
            "x\nX Stage Offset, Interval (um), # of Pixels for Excitation (0) :\t0\t-0.3\t101\nx\n"
        )
    pause = jfiles._pause

    def move_away(t):
        pause(t)
        if os.path.isfile(dsr_of(fns[0])) and sets[0].exists():
            for s in sets:
                s.unlink()

    monkeypatch.setattr(jfiles, "_pause", move_away)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        acq.run(dp(data), parse_setting_file=True, dz=0.3)
    said = [str(x.message) for x in w if "etting file" in str(x.message)]
    assert not sets[0].exists() and os.path.isfile(dsr_of(fns[1]))
    # (the second tile came after its setting file had gone: it goes as the first)
    assert len(said) == 1 and os.path.basename(fns[1]) in said[0], said
    assert os.path.basename(fns[0]) not in said[0] and "the other tiles" in said[0], said


def test_a_setting_file_that_breaks_after_its_tile_is_deskewed_changes_nothing(
    tmp_path, monkeypatch
):
    """(streaming, parity row PL8) it can't be parsed any more, and stays so for longer than two
    minutes while the run waits for the next tile: the run ended with MATLAB:badsubscript"""
    acq = _Acquisition(monkeypatch)
    data = tmp_path / "data"
    fns = [tile_fn(data, yi=y) for y in range(2)]
    for fn, t in zip(fns, (-5, 6), strict=True):
        acq.add(t, fn)
    data.mkdir()
    sets = [Path(fn[:-4] + "_Settings.txt") for fn in fns]
    for s in sets:
        s.write_text(
            "x\nX Stage Offset, Interval (um), # of Pixels for Excitation (0) :\t0\t-0.3\t101\nx\n"
        )
    pause = jfiles._pause

    def breaks(t):
        pause(t)
        if os.path.isfile(dsr_of(fns[0])) and sets[0].stat().st_size:
            sets[0].write_text("")
            os.utime(sets[0], (time.time(),) * 2)

    monkeypatch.setattr(jfiles, "_pause", breaks)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        acq.run(dp(data), parse_setting_file=True, dz=0.3)
    assert sets[0].stat().st_size == 0 and os.path.isfile(dsr_of(fns[1]))
    assert not [str(x.message) for x in w if "etting file" in str(x.message)]


@pytest.mark.parametrize("zarr", [False, True], ids=["tif", "zarr"])
def test_volumes_that_an_earlier_run_saved_are_stitched(tmp_path, zarr):
    """(parity row PL9) save_3d_stack=False asks for no new volumes; those of all files are there.
    One that is empty or missing, or that overwrite removes: refused"""
    data, csv = tiles_at(tmp_path, 0.108, 0.3)
    kw = {"dz": 0.3, "image_list_fullpaths": [csv], "axis_order": "-x,y,z", "save_zarr": zarr}
    run(data, stitch=True, **kw)
    want = read_zarr(stitched(data))
    shutil.rmtree(f"{data}matlab_stitch")
    run(data, stitch=True, save_3d_stack=False, **kw)
    same(read_zarr(stitched(data)), want)
    vol = Path(dsr_of(tile_fn(data))).with_suffix(".zarr" if zarr else ".tif")
    with pytest.raises(A.AutomaticProcessingError, match="save_3d_stack=True"):
        run(data, stitch=True, save_3d_stack=False, overwrite=True, **kw)
    assert vol.exists()
    shutil.rmtree(vol) if zarr else vol.unlink()
    for make in (lambda: None, vol.touch):
        make()
        with pytest.raises(A.AutomaticProcessingError, match="save_3d_stack=True"):
            run(data, stitch=True, save_3d_stack=False, **kw)


@pytest.mark.parametrize("mip", [None, True])
def test_volumes_that_are_not_saved_are_not_stitched(tmp_path, mip):
    """(parity row PL9) said before any work, and nothing is removed; it stopped at the first tile
    with "not a TIFF file" """
    data, csv = tiles_at(tmp_path, 0.108, 0.3)
    kept = Path(data) / "DSR" / "kept.tif"
    kept.parent.mkdir()
    kept.write_bytes(b"x")
    kw = {"dz": 0.3, "image_list_fullpaths": [csv], "save_3d_stack": False}
    with pytest.raises(A.AutomaticProcessingError, match="save_3d_stack=True") as e:
        run(data, stitch=True, overwrite=True, stitch_mip=mip, **kw)
    assert e.value.identifier == "petakit5d:pipeline:noVolumesToStitch"
    assert kept.is_file() and sorted(p.name for p in kept.parent.iterdir()) == ["kept.tif"]
    assert not os.path.exists(f"{data}matlab_stitch")
    run(data, stitch=False, **kw)
    assert os.path.getsize(dsr_of(tile_fn(data))) == 0


@pytest.mark.parametrize("kw", [{}, {"streaming": True}, {"online_stitch": True},
                                {"streaming": True, "online_stitch": True}], ids=str)  # fmt: skip
@pytest.mark.parametrize("clust", [False, True])
def test_every_stitching_gets_the_deskews_values(tmp_path, monkeypatch, pauses, clust, kw):
    """(parity row PL4) here and as a job, streaming and online: also the encoder's z step, which
    the deskew takes, and the axis order of the deskewed tiles"""
    from petakit5d.stitch import imagelist_generation as G

    data, csv = tiles_at(tmp_path, 0.0855, 0.3)
    for fn in Path(data).glob("*.tif"):
        os.utime(fn, (1e9, 1e9))
    monkeypatch.setattr(G, "estimate_actual_step_size_from_encoder", lambda d, dz: dz + 0.01)
    seen: dict[str, dict] = {}

    def step(self, func_str, *a):
        task = A.task_of(func_str)
        name = func_str.split("(")[0]
        seen[name] = task.kwargs
        if name == "XR_deskewRotateFrame":
            for fn in task.kwargs["frame_path"]:
                Path(dsr_of(fn)).touch()
        else:
            os.makedirs(stitched(data), exist_ok=True)
        return 1, 1, 1

    monkeypatch.setattr(A._State, "_run_here", step)
    monkeypatch.setattr(A._State, "_submit", step)
    if clust:
        from petakit5d.jobs import slurm

        there = SimpleNamespace(parse_cluster=True, job_log_fname="", job_log_error_fname="")
        monkeypatch.setattr(slurm, "check_slurm_cluster", lambda *a: there)
    run(data, xy_pixel_size=0.0855, dz=0.3, skew_angle=-31.5, stitch=True, parse_cluster=clust,
        image_list_fullpaths=[csv], axis_order="-x,y,z", dz_from_encoder=True,
        output_axis_order="xyz", resample_factor=(1, 2, 3), **kw)  # fmt: skip
    frame, stitch = seen["XR_deskewRotateFrame"], seen["XR_matlab_stitching_wrapper"]
    dz = 0.3 if kw.get("streaming") else 0.31  # (while streaming the encoder isn't read)
    for k in (frame, stitch):
        assert (k["xy_pixel_size"], k["dz"], k["skew_angle"]) == (0.0855, dz, -31.5)
    assert tuple(frame["resample_factor"]) == (1, 2, 3)  # (z, y, x)
    assert stitch["data_order"] == "x,y,z" and tuple(stitch["resample_factor"]) == (3, 2, 1)
    assert stitch["streaming"] is (clust and bool(kw.get("streaming")))
    assert stitch["online_stitch"] is bool(kw.get("online_stitch"))


@pytest.mark.parametrize("combined", [True, False])
@pytest.mark.parametrize("order", ["xyz", "yxz"])
def test_the_stitching_gets_the_axis_order_of_the_deskewed_tiles(tmp_path, order, combined):
    """(parity row PL4) the stitched volume of tiles saved in another axis order is the default
    one's with its axes in that order; MATLAB's stitching takes every tile for its default order
    and places them along other axes. (Tiles without an overlap, and no edge erosion: the split of
    an overlap and the erosion follow the order of the array's axes)"""
    out = {}
    for o in ("zyx", order):
        data, csv = tiles_at(tmp_path / o, PX, DZ, dy=TILE_Y + 4)
        run(data, stitch=True, image_list_fullpaths=[csv], axis_order="-x,y,z", edge_artifacts=0,
            output_axis_order=o, resample_factor=(1, 1, 1.5), dsr_combined=combined)  # fmt: skip
        out[o] = read_zarr(stitched(data))
    same(out[order], out["zyx"].transpose(["zyx".index(c) for c in order]))


def as_zarr(data: str) -> None:
    """a folder's raw tiffs as zarr"""
    for fn in list(Path(data).glob("*.tif")):
        write_zarr(read_tiff(str(fn)), str(fn.with_suffix(".zarr")))
        fn.unlink()


@pytest.mark.parametrize("raw, save_zarr", [("tif", True), ("zarr", False), ("zarr", True)])
def test_tiles_of_the_other_format_are_all_stitched(tmp_path, raw, save_zarr):
    """(parity row ST8) with deskewed tiles of another format than the raw files, MATLAB's
    stitching starts with the first tile's result, finds no other tile and stitches that one alone;
    here every combination of formats gives the volume of tiffs throughout"""
    out = []
    for k, (r, z) in enumerate([("tif", False), (raw, save_zarr)]):
        data, csv = tiles_at(tmp_path / str(k), PX, DZ)
        if r == "zarr":
            as_zarr(data)
        run(data, stitch=True, image_list_fullpaths=[csv], axis_order="-x,y,z", save_zarr=z)
        out.append(read_zarr(stitched(data)))
    same(out[1], out[0])


@POSIX
@pytest.mark.parametrize("raw, save_zarr", [("tif", True), ("zarr", False)])
def test_streaming_finds_raw_tiles_of_the_other_format(tmp_path, monkeypatch, raw, save_zarr):
    """(parity row ST8) the stitching's streaming waits for the raw and the deskewed tiles, each in
    its own format (MATLAB looks for the raw ones in the deskewed ones' format, until its limit)"""
    from petakit5d.stitch import dataset as SD
    from petakit5d.stitch import stitch_dataset

    data, csv = tiles_at(tmp_path, PX, DZ)
    if raw == "zarr":
        as_zarr(data)
    run(data, save_zarr=save_zarr, resample_factor=1)
    monkeypatch.setattr(SD, "_wait", lambda *a: None)
    stitch_dataset(data, csv, result_dir_name="direct", processed_dir_str="DSR", dsr=True,
                   channel_patterns=("CamA_ch0",), axis_order="-x,y,z", blend_method="none",
                   xcorr_shift=False, parse_cluster=False, streaming=True,
                   zarr_file=save_zarr)  # fmt: skip
    assert os.path.isdir(stitched(data, folder="direct"))


@pytest.mark.parametrize("raw", ["tif", "zarr"])
def test_the_format_of_the_raw_files_is_found(tmp_path, capsys, raw):
    """(parity row PL5) without zarr_file the files that are there are taken; the results keep
    save_zarr's format; an explicit value wins, and its error names the other format"""
    from petakit5d.pipeline import MatlabError

    data, csv = tiles_at(tmp_path, PX, DZ)
    if raw == "zarr":
        as_zarr(data)
    given = raw != "zarr"
    with pytest.raises(MatlabError, match=rf"2 \.{raw} that match.*zarr_file={not given} takes"):
        run(data, zarr_file=given)
    assert not os.path.isdir(f"{data}DSR")
    capsys.readouterr()
    run(data)
    assert capsys.readouterr().out.count("The input files are zarr") == (raw == "zarr")
    assert len(list(Path(f"{data}DSR").glob("*.tif"))) == 2


@pytest.mark.parametrize("n_zarr", [1, 2])
@pytest.mark.parametrize("zarr_file, save_zarr", [(None, True), (True, False)])
def test_a_half_converted_folder_is_stitched_with_all_tiles(tmp_path, zarr_file, save_zarr, n_zarr):
    """(parity row ST8) raw files in both formats: the tiles whose raw file has not the deskewed
    tiles' format aren't left out"""
    right, csv = tiles_at(tmp_path / "right", PX, DZ)
    run(right, stitch=True, image_list_fullpaths=[csv], axis_order="-x,y,z")
    data, csv = tiles_at(tmp_path / "data", PX, DZ)
    tiffs = sorted(Path(data).glob("*.tif"))
    for fn in tiffs if zarr_file else tiffs[:n_zarr]:
        write_zarr(read_tiff(str(fn)), str(fn.with_suffix(".zarr")))
    if zarr_file:
        for fn in tiffs[n_zarr:]:
            fn.unlink()
    run(data, stitch=True, image_list_fullpaths=[csv], axis_order="-x,y,z", zarr_file=zarr_file,
        save_zarr=save_zarr)  # fmt: skip
    same(read_zarr(stitched(data)), read_zarr(stitched(right)))


def test_volumes_without_a_deskewed_tile_are_left_out(tmp_path):
    """(parity row ST8) stitch_dataset with raw tiffs and zarr tiles of the second time point only:
    that one is stitched, as MATLAB does; a volume with some of its tiles waits for the others"""
    data, csv = tiles_at(tmp_path / "data", PX, DZ)
    first = sorted(Path(data).glob("*.tif"))
    late = [fn.with_name(fn.name.replace("Iter_0000", "Iter_0001")) for fn in first]
    for a, b in zip(first, late, strict=True):
        shutil.copy(a, b)
    lines = Path(csv).read_text().splitlines()
    more = [x.replace("Iter_0000", "Iter_0001") for x in lines[1:]]
    Path(csv).write_text("\n".join([*lines, *more]) + "\n")
    run(data, save_zarr=True)
    for fn in first:
        shutil.rmtree(f"{data}DSR/{fn.stem}.zarr")
    stitch_directly(data, csv, zarr_file=True, it=1)
    assert not os.path.exists(stitched(data, folder="direct"))
    shutil.rmtree(f"{data}direct")
    shutil.rmtree(f"{data}DSR/{late[1].stem}.zarr")
    with pytest.raises(FileNotFoundError):
        stitch_directly(data, csv, zarr_file=True, max_trial_num=1, it=1)


@pytest.mark.parametrize("stitch", [False, True])
def test_a_finished_run_again_without_its_raw_files(tmp_path, stitch):
    """(parity row PL5) the raw files were moved away since: MATLAB's warnings, no error, and
    nothing is removed; with overwrite an error, before anything is removed"""
    from petakit5d.pipeline import MatlabError

    data, csv = tiles_at(tmp_path, PX, DZ)
    kw = {"stitch": stitch, "image_list_fullpaths": [csv], "axis_order": "-x,y,z"}
    run(data, **kw)
    for fn in Path(data).glob("*.tif"):
        fn.unlink()
    with pytest.warns(UserWarning, match="No Tiff format"):
        run(data, **kw)
    with pytest.raises(MatlabError, match="There is no .tif or .zarr file"):
        run(data, overwrite=True, **kw)
    assert len(list(Path(f"{data}DSR").glob("*.tif"))) == 2
    assert os.path.isdir(stitched(data)) is stitch


def test_volumes_of_another_voxel_size_are_named(tmp_path):
    """(parity row PL4) volumes that MATLAB's pipeline, or the port's before, placed with 0.108 um
    are kept, and later ones would take their places: a warning says so"""
    data, csv = tiles_at(tmp_path, 0.216, DZ)
    kw = {"stitch": True, "image_list_fullpaths": [csv], "axis_order": "-x,y,z"}
    run(data, **kw)
    shutil.rmtree(stitched(data))
    with pytest.warns(UserWarning, match="another voxel size.*0.108 x 0.108 x 0.108 and 0.216 x"):
        run(data, xy_pixel_size=0.216, **kw)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        run(data, xy_pixel_size=0.216, overwrite=(False, False, True), **kw)
    assert not [w for w in rec if "another voxel size" in str(w.message)]


def test_both_formats_are_there(tmp_path, capsys):
    data, _ = tiles_at(tmp_path, PX, DZ)
    first = min(Path(data).glob("*.tif"))
    write_zarr(np.zeros((24, TILE_Y, 40), np.uint16), str(first.with_suffix(".zarr")))
    run(data)
    assert capsys.readouterr().out.count("Both .tif (2) and .zarr files (1) match") == 1
    assert len(list(Path(f"{data}DSR").glob("*.tif"))) == 2


def test_no_file_to_work_on(tmp_path):
    """(parity row PL5) an error for the call, a warning for one folder among several"""
    from petakit5d.pipeline import MatlabError

    data, _ = tiles_at(tmp_path / "a", PX, DZ)
    empty = tmp_path / "b"
    empty.mkdir()
    with pytest.raises(MatlabError, match="no such folder") as e:
        run([dp(empty), dp(tmp_path / "c")])
    assert "no .tif or .zarr" in str(e.value) and "\n" not in str(e.value)
    assert e.value.identifier == "petakit5d:pipeline:noInputFiles"
    with pytest.raises(MatlabError, match=r"'CamZ'.*2 \.tif that don't match"):
        run(data, channel_patterns=("CamZ",))
    with pytest.warns(UserWarning, match="1 of the 2 folders, which are left out"):
        run([data, dp(empty)])
    assert len(list(Path(f"{data}DSR").glob("*.tif"))) == 2


def test_streaming_takes_the_format_that_comes(tmp_path, pauses, monkeypatch):
    """(parity row PL5) with streaming no error while the folder is empty; the format is that of
    the first files"""
    raw, _ = tiles_at(tmp_path / "raw", PX, DZ)
    as_zarr(raw)
    data = tmp_path / "data"
    data.mkdir()

    def pause(t):
        pauses.append(t)
        if len(pauses) == 2:
            for fn in Path(raw).glob("*.zarr"):
                shutil.copytree(fn, data / fn.name)
                os.utime(data / fn.name, (1e9, 1e9))

    monkeypatch.setattr(A, "_pause", pause)
    run(dp(data), streaming=True, max_wait_loop_num=4, max_modify_time=0)
    assert len(list((data / "DSR").glob("*.tif"))) == 2


def test_streaming_takes_tiffs_that_come_after_zarr_files(tmp_path, pauses, monkeypatch, capsys):
    """(parity row PL5) zarr files that are there at the start (converted time points) don't keep
    the tiffs of the acquisition out"""
    hold, _ = tiles_at(tmp_path / "hold", PX, DZ)
    data, _ = tiles_at(tmp_path / "data", PX, DZ)
    as_zarr(data)
    for fn in Path(data).glob("*.zarr"):
        os.utime(fn, (1e9, 1e9))

    def pause(t):
        pauses.append(t)
        if len(pauses) == 2:
            for fn in Path(hold).glob("*.tif"):
                new = Path(data) / fn.name.replace("Iter_0000", "Iter_0001")
                shutil.copy(fn, new)
                os.utime(new, (1e9, 1e9))

    monkeypatch.setattr(A, "_pause", pause)
    run(data, streaming=True, max_wait_loop_num=4, max_modify_time=0)
    done = sorted(p.name[10:14] for p in Path(f"{data}DSR").glob("*.tif"))
    assert done == ["0000", "0000", "0001", "0001"]
    assert capsys.readouterr().out.count("Tiff files came") == 1


def said_of_steps(record) -> list[str]:
    return [str(w.message) for w in record if "contradicts the call" in str(w.message)]


@pytest.mark.parametrize(
    "step, kw, said",
    [
        (0.3, {}, None),
        (0.301, {}, None),
        (0.25, {}, "stage interval is 0.25 um, and dz is 0.3"),
        (-0.3, {}, "interval is negative, and flip_zstack is False"),
        (-0.3, {"flip_zstack": True}, None),
        (0.3, {"flip_zstack": True}, "interval is positive, and flip_zstack is True"),
        (-0.3, {"parse_setting_file": True}, None),
        (-0.25, {"parse_setting_file": True}, "stage interval is 0.25 um"),
        (0.25, {"objective_scan": True}, None),
        (0.25, {"z_stage_scan": True}, None),
        ("damaged", {}, None),
        (None, {}, None),
    ],
)
def test_a_setting_file_that_contradicts_the_call(tmp_path, step, kw, said):
    """(parity row PL6) one warning per data path, by the pipeline and the deskew"""
    from petakit5d.deskew_rotate import deskew_rotate_dataset

    data, _ = tiles_at(tmp_path, PX, step if isinstance(step, float) else 1.0)
    for fn in Path(data).glob("*_Settings.txt"):
        if step is None:
            fn.unlink()
        elif step == "damaged":
            fn.write_text("nothing")
    calls = [lambda: run(data, dz=0.3, **kw)]
    calls.append(lambda: deskew_rotate_dataset(data, dz=0.3, channel_patterns=("CamA_ch0",),
                 parse_cluster=False, dsr_dir_name="DSR2/", **kw))  # fmt: skip
    for call in calls:
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            call()
        got = said_of_steps(rec)
        assert len(got) == (said is not None)
        assert said is None or (said in got[0] and "\n" not in got[0])


def test_the_stitching_gets_the_job_options(tmp_path, monkeypatch):
    """(parity row PL7) master_compute and job_log_dir reach the stitching, whose jobs MATLAB
    makes with the defaults"""
    data, csv = tiles_at(tmp_path, PX, DZ)
    seen = []
    real = A._State._stitch_string
    monkeypatch.setattr(
        A._State, "_stitch_string", lambda s, fd: seen.append(real(s, fd)) or seen[-1]
    )
    run(data, stitch=True, image_list_fullpaths=[csv], axis_order="-x,y,z", master_compute=False,
        job_log_dir=dp(tmp_path / "my logs"))  # fmt: skip
    kw = A.task_of(seen[0]).kwargs
    assert kw["master_compute"] is False
    assert kw["job_log_dir"].replace("\\", "/") == dp(tmp_path / "my logs").replace("\\", "/")


def test_the_input_box_reaches_the_deskew_as_a_python_box(tmp_path, strings):
    data = tmp_path / "data"
    dataset(cams=("A",), sub="")(data)
    run(dp(data), input_bbox=(1, 2, 4, 20, 30, 38))
    assert "'inputBbox',[3,5,2,30,38,20]," in strings[0]
    assert tuple(A.task_of(strings[0]).kwargs["input_bbox"]) == (1, 2, 4, 20, 30, 38)


def test_image_lists_stay_with_their_datasets(tmp_path, strings, monkeypatch):
    """(AutomaticProcessingTest/imageListsStayWithTheirDatasets) the data paths are sorted
    (unique) and the image lists follow them (until e3fbccc they kept the given order, so
    datasets given out of order got each other's lists)"""
    paths, csvs = [], []
    for d in ("b", "a"):
        data, csv = two_tiles(tmp_path / d)
        paths.append(data)
        csvs.append(csv)
    run(paths, stitch=True, image_list_fullpaths=csvs, axis_order="-x,y,z")
    stitch = [s for s in strings if s.startswith("XR_matlab_stitching_wrapper(")]
    assert stitch
    for s in stitch:
        data, csv = A._split_call(s)[1][:2]
        assert csv == f"{data}ImageList.csv", f"Dataset {data} got another image list."


def _clock_of(pauses: list):
    """a virtual clock that only the pauses (s) advance; a run that goes on without one fails"""
    asked = [0]

    def minutes():
        asked[0] += 1
        assert asked[0] <= 1000, "The run looks for files without a pause."
        return sum(pauses) / 60

    return minutes


class _Acquisition:
    """a streaming run on a virtual clock: pauses advance it, files come at their times (minutes
    from the start; copied in ``lag`` minutes after they were written), and a run that goes on
    after ``limit`` minutes fails"""

    def __init__(self, monkeypatch, limit=200):
        real = time.time
        self.t, self.start, self.limit = 0.0, real(), limit
        self.files, self.pauses, self.looks = [], [], 0
        monkeypatch.setattr(time, "time", lambda: real() + self.t * 60)
        monkeypatch.setattr(A, "_minutes", lambda: self.t)
        monkeypatch.setattr(jfiles, "_pause", self._pause)
        from petakit5d.pipeline import filenames

        parse = filenames.parse_dataset_filenames

        def look(*a, **k):
            self.looks += 1
            assert self.looks <= 2 * limit + 2, "The run looks for files without a pause."
            return parse(*a, **k)

        monkeypatch.setattr(filenames, "parse_dataset_filenames", look)

    def add(self, t, fn, lag=0.0):
        self.files.append((t, fn, t - lag))

    def _come(self):
        for f in [f for f in self.files if f[0] <= self.t]:
            self.files.remove(f)
            os.makedirs(os.path.dirname(f[1]), exist_ok=True)
            synth.write_tiff(f[1], np.zeros(SMALL, np.uint16))
            when = self.start + f[2] * 60
            os.utime(f[1], (when, when))

    def _pause(self, seconds):
        self.pauses.append(seconds)
        self.t += seconds / 60
        assert self.t <= self.limit, f"The run did not end in {self.limit} minutes."
        self._come()

    def run(self, paths, **kw):
        self._come()
        run(paths, streaming=True, **kw)


class _LateList:
    """a streaming run whose tiles are there (5 minutes old), and whose image list comes ``at``
    minutes after its start (None: never), written in two parts, ``slow`` minutes apart"""

    def __init__(self, tmp_path, monkeypatch, at, slow=0.0):
        self.data, self.csv = tiles_at(tmp_path, 0.108, 0.3)
        for p in Path(self.data).glob("*.tif"):
            _age(p, 5)
        self.acq = _Acquisition(monkeypatch)
        self.text, self.at, self.slow = Path(self.csv).read_text(), at, slow
        os.remove(self.csv)
        self.acq._come = self._come
        self.kw = {"dz": 0.3, "stitch": True, "axis_order": "-x,y,z",
                   "image_list_fullpaths": [self.csv]}  # fmt: skip

    def _come(self):
        if self.at is None or self.acq.t < self.at:
            return
        have = Path(self.csv).read_text() if os.path.exists(self.csv) else ""
        lines = self.text.splitlines(keepends=True)
        want = "".join(lines[:-1]) if self.acq.t < self.at + self.slow else self.text
        if have != want:
            Path(self.csv).write_text(want)
            os.utime(self.csv, (time.time(),) * 2)

    def run(self, **kw):
        self.acq.run(self.data, **{**self.kw, **kw})

    @property
    def said(self):
        """the list as the run's messages name it: with '/' on Windows too"""
        return f"The image list {slash_path(self.csv)}"


@pytest.mark.parametrize("slow", [0, 0.9], ids=["at once", "in parts"])
def test_streaming_waits_for_the_image_list(tmp_path, monkeypatch, capsys, slow):
    """(parity row PL10) it comes 3 minutes after the start, when the tiles are deskewed: the run
    ended with FileNotFoundError; a list that is still written is not read"""
    late = _LateList(tmp_path, monkeypatch, 3, slow)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        late.run()
    same(read_zarr(stitched(late.data)), stitch_directly(late.data, late.csv))
    assert not [x for x in record if "image list" in str(x.message)]
    assert capsys.readouterr().out.count(f"{late.said} is not there yet") == 1


def test_streaming_reads_a_list_that_keeps_changing(tmp_path, monkeypatch, capsys):
    """(parity row PL10) something writes the list again before each look, as a program that syncs
    it does: the run waited for it for ever"""
    late = _LateList(tmp_path, monkeypatch, 3)
    come = late._come

    def written_again():
        come()
        if late.acq.t >= 3:
            os.utime(late.csv, (time.time(),) * 2)

    late.acq._come = written_again
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        late.run()
    same(read_zarr(stitched(late.data)), stitch_directly(late.data, late.csv))
    said = f"{late.said} came at least 10 minutes ago and may still be changing"
    assert capsys.readouterr().out.count(said) == 1
    # (not also the raw files' warning, which says that the run waits on)
    assert not [x for x in record if "held back" in str(x.message)]
    assert late.acq.t < 3 + 10 + 12  # (the list's 10 minutes, and max_modify_time)


def test_streaming_ends_without_the_image_list(tmp_path, monkeypatch, capsys):
    """(parity row PL10) it never comes: the run ends when one without stitching ends, names the
    list, and pk5d ends with 1"""
    from petakit5d.cli.main import main

    ends = []
    for stitch in (False, True):
        with monkeypatch.context() as m:
            late = _LateList(tmp_path / str(stitch), m, None)
            kw = {**LOCAL, **late.kw, "streaming": True, "stitch": stitch}
            argv = [f"--{k.replace('_', '-')}={json.dumps(v)}" for k, v in kw.items()]
            with warnings.catch_warnings(record=True) as record:
                warnings.simplefilter("always")
                assert main(["automatic_processing", late.data, *argv]) == int(stitch)
            ends.append(late.acq.t)
        assert len(list(Path(late.data, "DSR").glob("*.tif"))) == 2
    assert ends[0] == ends[1]
    named = [str(x.message) for x in record if os.path.basename(late.csv) in str(x.message)]
    assert len(named) == 1 and "image list" in named[0], named
    assert "result not made" in capsys.readouterr().out


@POSIX
@pytest.mark.parametrize("at", [3, None], ids=["comes", "never"])
def test_streaming_in_cluster_mode_waits_for_the_image_list(
    tmp_path, monkeypatch, fake_slurm, submitted, at
):
    """(parity row PL10) no stitching job goes out before the list is there"""
    late = _LateList(tmp_path, monkeypatch, None)
    late.run()  # (the tiles are deskewed)
    late.at, late.acq.t, late.acq.looks = at, 0.0, 0
    for p in Path(late.data).glob("*.tif"):
        _age(p, 5)
    when = []
    real = single.submit_single_job
    monkeypatch.setattr(
        single, "submit_single_job", lambda *a, **k: when.append(late.acq.t) or real(*a, **k)
    )
    logs = tmp_path / "logs"
    logs.mkdir()
    late.run(parse_cluster=True, job_log_dir=str(logs), max_trial_num=1)
    assert len(submitted) == (at is not None) and all(t >= 3 for t in when)


def test_a_list_missing_without_streaming_is_as_before(tmp_path):
    data, csv = tiles_at(tmp_path, 0.108, 0.3)
    os.remove(csv)
    with pytest.warns(UserWarning, match="set stitch option as False"):
        run(data, dz=0.3, stitch=True, axis_order="-x,y,z", image_list_fullpaths=[csv])
    assert len(list(Path(data, "DSR").glob("*.tif"))) == 2 and not os.path.exists(stitched(data))


def test_streaming_ends_when_no_new_file_comes(tmp_path, monkeypatch):
    """(parity row PL1) the newest file is 2 minutes old at the start and no other comes: with
    the default settings the run ends after 10 minutes, a pause of 30 s before each look
    (MATLAB, and the port before, kept the age of the last look with new files, so the run
    never ended, and looked for files without a pause after the 10th idle round)"""
    acq = _Acquisition(monkeypatch)
    fn = tile_fn(tmp_path / "data")
    acq.add(-2, fn)
    acq.run(dp(tmp_path / "data"))
    assert os.path.isfile(dsr_of(fn))
    assert acq.pauses == [30] * 20 and acq.looks == 21, (acq.pauses, acq.looks)


def test_streaming_ends_as_matlabs_when_the_files_are_old(tmp_path, monkeypatch):
    """(MATLAB's rule, kept) the files are older than max_modify_time at the start: the run ends
    after max_wait_loop_num idle rounds"""
    acq = _Acquisition(monkeypatch)
    acq.add(-20, tile_fn(tmp_path / "data"))
    acq.run(dp(tmp_path / "data"))
    assert acq.pauses == [30] * 10 and acq.looks == 11, (acq.pauses, acq.looks)


def test_streaming_opens_each_file_once(tmp_path, monkeypatch, opened):
    """(parity row PL2) the files' times on the server are asked once a run, not at each look"""
    acq = _Acquisition(monkeypatch)
    fns = [tile_fn(tmp_path / "data", yi=i) for i in range(5)]
    for t, fn in zip([-20, -20, -20, 3, 8], fns, strict=True):
        acq.add(t, fn)
    acq.run(dp(tmp_path / "data"))
    assert acq.looks > 20 and all(os.path.isfile(dsr_of(fn)) for fn in fns)
    raw = {os.path.basename(fn) for fn in fns}
    assert sorted(x for x in opened if x in raw) == sorted(raw)


def _write_page_by_page(path, vol):
    """an uncompressed TIFF as a camera program writes it: each slice, then its directory"""
    nz, ny, nx = vol.shape
    out, link = bytearray(b"II" + struct.pack("<HI", 42, 0)), 4
    for page in vol.astype("<u2"):
        data, n = len(out), 8
        out += page.tobytes()
        struct.pack_into("<I", out, link, len(out))
        out += struct.pack("<H", n)
        for tag, value in ((256, nx), (257, ny), (258, 16), (259, 1), (262, 1), (273, data),
                           (278, ny), (279, page.nbytes)):  # fmt: skip
            out += struct.pack("<HHII", tag, 4, 1, value)
        link = len(out)
        out += struct.pack("<I", 0)
    Path(path).write_bytes(out)


def test_streaming_waits_for_a_file_still_written_though_stat_shows_it_old(
    tmp_path, monkeypatch, stat_shows
):
    """(parity row PL2) at the start a third of the second file is there, and stat gives an old
    time; the rest comes 2 minutes later. The result is that of the whole stack, not of the cut
    one, which reads as a shorter stack without an error"""
    acq = _Acquisition(monkeypatch)
    raw = raw_volume()
    whole, data = tmp_path / "whole", tmp_path / "data"
    for d in (whole, data):
        d.mkdir()
        for y in range(2):
            _write_page_by_page(tile_fn(d, yi=y), raw)
            _age(tile_fn(d, yi=y), 20)
    run(dp(whole))
    fn = tile_fn(data, yi=1)
    content = Path(fn).read_bytes()
    Path(fn).write_bytes(content[: len(content) // 3])
    assert 1 <= read_tiff(fn).shape[0] <= raw.shape[0] // 3
    stat_shows(fn, acq.start - 1200)
    come = acq._come

    def rest():
        come()
        if acq.t <= 2:  # (written to until then)
            Path(fn).write_bytes(content if acq.t == 2 else content[: len(content) // 3])
            os.utime(fn, (acq.start + acq.t * 60,) * 2)

    monkeypatch.setattr(acq, "_come", rest)
    acq.run(dp(data))
    for y in range(2):
        same(read_tiff(dsr_of(tile_fn(data, yi=y))), read_tiff(dsr_of(tile_fn(whole, yi=y))))


@pytest.mark.parametrize(
    ("times", "channels", "kw"),
    [
        # one of the three default patterns has files, one every 40 s
        ([i * 2 / 3 for i in range(8)], 1, {}),
        ([0], 1, {}),
        # nothing else keeps the run going until the only file is old enough
        ([0], 1, {"max_modify_time": 0, "max_wait_loop_num": 0}),
        # an old file, and a last one that is too young when the old one is done
        ([-60, 0], 1, {"max_modify_time": 0, "max_wait_loop_num": 0}),
        ([i * 1.5 for i in range(4)], 3, {}),
        ([i * 1.5 for i in range(4)], 3, {"min_modify_time": 3, "max_modify_time": 2}),
    ],
    ids=["every_40_s", "one", "one_no_wait", "last", "three_channels", "limit_over_the_end"],
)
def test_streaming_takes_every_file_and_none_too_young(tmp_path, monkeypatch, times, channels, kw):
    """(parity row PL2) no file is taken before min_modify_time, and none is left at the end"""
    from petakit5d.pipeline import filenames

    acq = _Acquisition(monkeypatch)
    patterns = ["CamA_ch0", "CamA_ch1", "CamB_ch0"]
    written = {}
    for i, t in enumerate(times):
        for ch in patterns[:channels]:
            fn = tile_fn(tmp_path / "data", ch, i)
            acq.add(t, fn)
            written[os.path.basename(fn)] = t
    first, look = {}, filenames.parse_dataset_filenames

    def spy(*a, **k):
        r = look(*a, **k)
        for x in r.fnames:
            first.setdefault(x, acq.t)
        return r

    monkeypatch.setattr(filenames, "parse_dataset_filenames", spy)
    acq.run(dp(tmp_path / "data"), channel_patterns=patterns, **kw)
    assert first.keys() == written.keys()
    waits = [first[x] - t for x, t in written.items() if t >= 0]
    limit = kw.get("min_modify_time", 1)
    # (30 s between looks; the files come at a look, up to 30 s after they were written)
    assert min(waits) >= limit and max(waits) <= limit + 1, waits
    assert all(os.path.isfile(dsr_of(tile_fn(tmp_path / "data", ch, i)))
               for i in range(len(times)) for ch in patterns[:channels])  # fmt: skip


def test_streaming_counts_a_new_file_with_an_old_time_from_when_it_came(tmp_path, monkeypatch):
    """(parity row PL2) a file that comes during the run and is dated two days back (a copy with
    its old time, a file server whose clock is behind), and grows for 2 minutes, is taken a
    minute after its last change"""
    acq = _Acquisition(monkeypatch)
    old, new = (tile_fn(tmp_path / "data", yi=i) for i in range(2))
    acq.add(-20, old)
    come, taken = acq._come, []

    def copied():
        come()
        if 1 <= acq.t <= 3:
            synth.write_tiff(new, np.zeros((2, 4, round(2 * acq.t)), np.uint16))
            os.utime(new, (acq.start - 2 * 86400,) * 2)

    def here(self, fs):
        taken.append((os.path.basename(re.search(r"'([^']*\.tif)'", fs)[1]), acq.t))
        synth.write_tiff(dsr_of(old if taken[-1][0] in old else new), np.zeros(SMALL, np.uint16))

    monkeypatch.setattr(acq, "_come", copied)
    monkeypatch.setattr(A._State, "_run_here", here)
    acq.run(dp(tmp_path / "data"))
    assert taken == [(os.path.basename(old), 0), (os.path.basename(new), 4)]


def test_streaming_without_an_end_is_refused(tmp_path, monkeypatch):
    """with min_modify_time=inf no file is ever old enough, and the run waits for them (MATLAB
    never ends)"""
    acq = _Acquisition(monkeypatch)
    acq.add(-20, tile_fn(tmp_path / "data"))
    with pytest.raises(A.AutomaticProcessingError, match="min_modify_time is inf"):
        acq.run(dp(tmp_path / "data"), min_modify_time=float("inf"))
    assert acq.pauses == []


@pytest.mark.parametrize("first", [2, 4.8], ids=["taken", "left_out"])
def test_streaming_goes_on_when_files_come_after_old_ones(tmp_path, monkeypatch, first):
    """(parity row PL1) old files at the start, then one every 6 minutes: a new file, also one
    left out as too recent at the last look before the end, makes the run go on (MATLAB, and the
    port before, ended after 5 minutes)"""
    acq = _Acquisition(monkeypatch)
    data = tmp_path / "data"
    fns = [tile_fn(data, yi=i) for i in range(5)]
    for t, fn in zip([-60, *(first + 6 * i for i in range(4))], fns, strict=True):
        acq.add(t, fn)
    acq.run(dp(data))
    assert [os.path.isfile(dsr_of(fn)) for fn in fns] == [True] * 5, f"Ended at {acq.t} min."


@pytest.mark.parametrize(
    ("every", "parts", "lag", "kw"),
    [
        # one of the three default channel patterns has files: MATLAB's age of the newest files
        # is that of the third newest, here 8 to 11 minutes and more while files still come
        (4, 0, 0, {"channel_patterns": ["CamA_ch0", "CamA_ch1", "CamB_ch0"]}),
        (4.8, 0, 0, {"channel_patterns": ["CamA_ch0", "CamA_ch1", "CamB_ch0"]}),
        (5.5, 0, 0, {"channel_patterns": ["CamA_ch0", "CamA_ch1", "CamB_ch0"]}),
        # a volume is left for later until it is min_modify_time x its number of files old
        (5, 11, 0, {}),
        (5, 0, 0, {"min_modify_time": 12}),
        # copied in with their old modification times
        (5, 0, 6, {}),
        (5, 0, 12, {}),
        (9.5, 0, 0, {}),
    ],
    ids=[
        "third_newest_4",
        "third_newest_4.8",
        "third_newest_5.5",
        "partial_files",
        "min_modify_time",
        "copied_6_min_late",
        "copied_12_min_late",
        "every_9.5_min",
    ],
)
def test_streaming_goes_on_while_files_come(tmp_path, monkeypatch, every, parts, lag, kw):
    """(parity row PL1) files that come less than max_modify_time minutes apart are all
    processed, whatever their modification times and the files left for later"""
    acq = _Acquisition(monkeypatch)
    data = tmp_path / "data"
    fns = [tile_fn(data, yi=i) for i in range(6)]
    for i, fn in enumerate(fns):
        acq.add(i * every, fn, lag)
        for k in range(1, parts + 1):
            acq.add(i * every, f"{fn[:-4]}_part{k:04d}.tif", lag)
    acq.run(dp(data), **kw)
    assert [os.path.isfile(dsr_of(fn)) for fn in fns] == [True] * 6, f"Ended at {acq.t} min."


def test_streaming_goes_on_after_a_gap_while_files_are_processed(tmp_path, monkeypatch):
    """(parity row PL1) no file for 15 minutes while the first one's job is queued, then a file
    every 7 minutes: the gap does not count once files come again"""
    acq = _Acquisition(monkeypatch)
    data = tmp_path / "data"
    times = [0, 15, 22, 29, 36, 43]
    for i, t in enumerate(times):
        acq.add(t, tile_fn(data, yi=i))
    seen = {}

    def job(self, f):
        """a job in place of the file's processing: 25 minutes for the first file, no time for
        the others"""
        t = seen.setdefault(self.fnames[f], acq.t)
        self.active[f] = [True, False]
        self.done[f] = [acq.t - t >= (25 if f == 0 else 0), True]

    monkeypatch.setattr(A._State, "_file", job)
    acq.run(dp(data))
    assert len(seen) == 6, f"Ended at {acq.t} min with {len(seen)} of 6 files."


def test_streaming_ends_in_a_gap_longer_than_max_modify_time(tmp_path, monkeypatch):
    """(parity row PL1) as documented; a larger max_modify_time waits for the next file"""
    for name, kw, n in (("a", {}, 1), ("b", {"max_modify_time": 20}, 2)):
        with monkeypatch.context() as m:
            acq = _Acquisition(m)
            data = tmp_path / name
            for i, t in enumerate((0, 15)):
                acq.add(t, tile_fn(data, yi=i))
            acq.run(dp(data), **kw)
        assert len(list((data / "DSR").glob("*.tif"))) == n


def test_streaming_ends_when_the_raw_files_are_moved_away(tmp_path, monkeypatch):
    """(parity row PL1) MATLAB, and the port before, never ended then"""
    acq = _Acquisition(monkeypatch)
    fn = tile_fn(tmp_path / "data")
    acq.add(-2, fn)
    pause = jfiles._pause

    def move_away(t):
        pause(t)
        if acq.t == 4:
            os.remove(fn)

    monkeypatch.setattr(jfiles, "_pause", move_away)
    acq.run(dp(tmp_path / "data"))
    assert os.path.isfile(dsr_of(fn))


@pytest.mark.parametrize("n", [1, 2], ids=["one_folder", "one_of_two_folders"])
def test_streaming_waits_for_the_first_files(tmp_path, monkeypatch, n):
    """(parity row PL1) a data folder without files for longer than max_modify_time: the run
    waits for its first ones, as MATLAB's, and pauses in every idle round (MATLAB, and the port
    before, looked without a pause after the 10th)"""
    acq = _Acquisition(monkeypatch)
    paths = [tmp_path / f"d{d}" for d in range(n)]
    late = tile_fn(paths[-1])
    if n == 2:
        acq.add(-2, tile_fn(paths[0], yi=1))
    acq.add(40, late)
    acq.run([dp(p) for p in paths])
    assert os.path.isfile(dsr_of(late)), "The file that came later was not processed."
    assert set(acq.pauses) == {30} and acq.looks == len(acq.pauses) + 1


def test_a_file_s_flip_is_not_the_default_of_files_found_later(tmp_path, monkeypatch):
    """(parity row PL8) in MATLAB flipZstack takes the last deskewed file's flip, and the streaming
    look for new files gets it; the port's looks get the call's"""
    from petakit5d.pipeline import filenames

    data = tmp_path / "data"
    data.mkdir()
    synth.write_tiff(tile_fn(data), np.zeros(SMALL, np.uint16))
    _age(tile_fn(data), 5)
    real = filenames.parse_dataset_filenames
    flips = []

    def spy(*a, **k):
        flips.append(a[3])
        r = real(*a, **k)
        r.flip_zstack[:] = True
        return r

    monkeypatch.setattr(filenames, "parse_dataset_filenames", spy)
    monkeypatch.setattr(jfiles, "_pause", lambda t: None)
    run(dp(data), streaming=True, max_modify_time=1, max_wait_loop_num=1)
    assert flips[0] is False and flips[1:] and all(f is False for f in flips[1:]), flips


def test_streaming_adds_new_files_named_as_another_datasets_files(tmp_path, monkeypatch):
    """(AutomaticProcessingTest/streamingAddsNewFilesNamedAsAnotherDatasetsFiles) a new file is
    one with no listed file of its name in its data folder (until e3fbccc a file was left out if
    any listed name of any dataset contained its name)"""
    d1, d2, stage = tmp_path / "d1", tmp_path / "d2", tmp_path / "stage"
    for d in (d1, d2, stage):
        d.mkdir()
    for fn in (tile_fn(d1), tile_fn(d2, yi=1), tile_fn(stage)):
        synth.write_tiff(fn, np.zeros(SMALL, np.uint16))
        _age(fn, 5)

    calls = []

    def pause(t):
        calls.append(t)
        if os.path.exists(tile_fn(stage)):
            shutil.move(tile_fn(stage), tile_fn(d2))

    monkeypatch.setattr(jfiles, "_pause", pause)
    monkeypatch.setattr(A, "_minutes", _clock_of(calls))
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + sum(calls))
    run([dp(d1), dp(d2)], streaming=True, max_modify_time=1, max_wait_loop_num=2)
    assert os.path.isfile(dsr_of(tile_fn(d1)))
    assert os.path.isfile(dsr_of(tile_fn(d2))), (
        "The new file of the second dataset was not processed."
    )


def test_the_axis_order_check_never_raises(tmp_path):
    """(MATLAB's quirk) ~regexpi(...) is false for a match and for none"""
    data = tmp_path / "data"
    dataset(cams=("A",), sub="")(data)
    with pytest.warns(UserWarning, match="does not exist"):
        run(dp(data), stitch=True, image_list_fullpaths=[f"{data}/none.csv"], axis_order="q")
    assert os.path.isdir(f"{data}/matlab_stitch"), "the stitching folder is made all the same"


def test_resample_settings():
    """XR_checkResampleSetting: 'given' completes one or two values; 'xy_isotropic' makes the
    rotated voxels isotropic; an empty 'given' fails"""
    assert A.check_resample_setting("given", [2], False, SKEW, PX, DZ)[0] == [2, 2, 2]
    assert A.check_resample_setting("given", [2, 3], False, SKEW, PX, DZ)[0] == [2, 2, 3]
    assert A.check_resample_setting("isotropic", None, False, SKEW, PX, DZ)[0] == [1, 1, 1]
    r, z_aniso = A.check_resample_setting("xy_isotropic", None, False, SKEW, PX, DZ)
    assert r[:2] == [1, 1] and r[2] == pytest.approx(1.17615334908839, rel=1e-14)
    assert z_aniso == pytest.approx(np.sin(np.deg2rad(SKEW)) * DZ / PX, rel=1e-15)
    assert A.check_resample_setting("xy_isotropic", None, True, SKEW, PX, DZ)[1] == DZ / PX
    with pytest.raises(A.AutomaticProcessingError, match="must not be empty"):
        A.check_resample_setting("given", None, False, SKEW, PX, DZ)


def test_ff_images_are_picked_by_contains(tmp_path):
    """a file that no channel pattern contains (a pattern that matched as an expression) has
    no flat field: MATLAB's error"""
    data = tmp_path / "data"
    dataset(cams=("A",), ff=True, sub="")(data)
    with pytest.raises(A.AutomaticProcessingError) as e:
        run(dp(data), channel_patterns=("CamA.*ch0",), ff_correction=True,
            ff_image_paths=[f"{data}/FF/ff_A.tif"],
            background_paths=[f"{data}/FF/bg_A.tif"])  # fmt: skip
    assert e.value.identifier == "MATLAB:needMoreRhsOutputs"


def test_young_tmp_marker_is_another_process_file(tmp_path, monkeypatch):
    """(local mode) a file whose .tmp marker is younger than unit_wait_time minutes is left;
    the round waits 30 s, then takes it over"""
    data = tmp_path / "data"
    small_tiles(data, 1)
    os.makedirs(f"{data}/DSR")
    marker = f"{data}/DSR/{os.path.basename(tile_fn(data))[:-4]}.tmp"
    Path(marker).touch()
    waits = []

    def wait(groups, t):
        waits.append(t)
        os.utime(marker, (1, 1))
        return False

    monkeypatch.setattr(jfiles, "wait_for_files", wait)
    run(dp(data))
    assert waits == [30.0]
    assert os.path.isfile(dsr_of(tile_fn(data))) and not os.path.exists(marker)


def test_a_marker_just_renewed_is_left_though_stat_shows_it_old(tmp_path, monkeypatch, stat_shows):
    """another machine took the file a moment ago and this one's stat still gives the marker's
    earlier time: the file is left to it"""
    data = tmp_path / "data"
    small_tiles(data, 1)
    os.makedirs(f"{data}/DSR")
    marker = f"{data}/DSR/{os.path.basename(tile_fn(data))[:-4]}.tmp"
    Path(marker).touch()
    stat_shows(marker, 1000)
    waits = []

    def wait(groups, t):
        waits.append(os.path.exists(dsr_of(tile_fn(data))))
        os.utime(marker, (1, 1))
        return False

    monkeypatch.setattr(jfiles, "wait_for_files", wait)
    run(dp(data))
    assert waits == [False] and os.path.isfile(dsr_of(tile_fn(data)))


def test_a_file_deleted_during_the_run_is_finished(tmp_path, monkeypatch):
    data = tmp_path / "data"
    fns = small_tiles(data, 2)
    real, waits = A._State._deskew, []
    monkeypatch.setattr(A, "_wait_for_files", lambda groups, t: waits.append(t))
    monkeypatch.setattr(jfiles, "_clock", lambda: sum(waits))

    def deskew(self, f, frame, *a):
        if f == 0:
            os.remove(fns[1])
        return real(self, f, frame, *a)

    monkeypatch.setattr(A._State, "_deskew", deskew)
    run(dp(data))
    assert os.path.isfile(dsr_of(fns[0])) and not os.path.exists(dsr_of(fns[1]))


@pytest.mark.cluster
@pytest.mark.slow
def test_cluster_mode_gives_the_local_trees():
    """the demo's parameters (two cameras, two time points, flat field, stitching) in local mode
    and in cluster mode (a job per file and one stitching job, the master computing none): the
    same DSR files, MIPs, stitched volumes and their MIPs"""
    import uuid

    scratch = os.environ.get("PETAKIT5D_TEST_SLURM_SCRATCH")
    if not scratch or not os.path.isdir(scratch):
        pytest.skip("PETAKIT5D_TEST_SLURM_SCRATCH names no folder")
    root = Path(scratch) / f"pk5d_pipeline_test_{uuid.uuid4().hex[:12]}"
    try:
        trees = []
        for mode in ("local", "cluster"):
            d = root / mode
            dataset(cams=("B", "A"), iters=(0, 1), ff=True, sub="")(d)
            logs = root / f"logs_{mode}"
            logs.mkdir(parents=True)
            run(dp(d), channel_patterns=("CamB_ch0", "CamA_ch0"), stitch=True,
                image_list_fullpaths=[f"{d}/ImageList.csv"], axis_order="-x,y,z",
                ff_correction=True, const_offset=1,
                ff_image_paths=[f"{d}/FF/ff_B.tif", f"{d}/FF/ff_A.tif"],
                background_paths=[f"{d}/FF/bg_B.tif", f"{d}/FF/bg_A.tif"],
                parse_cluster=mode == "cluster", master_compute=False,
                config_file=os.environ["PETAKIT5D_TEST_SLURM_CONFIG"],
                job_log_dir=str(logs))  # fmt: skip
            trees.append(d)
        logs = [f.read_text() for f in (root / "logs_cluster").rglob("job_*.out")]
        assert sum(t.count("Deskew, rotate and resample") for t in logs) >= 8, logs
        a, b = _results(trees[0]), _results(trees[1])
        # 8 DSR files and their MIPs, 4 stitched volumes and their MIPs
        assert sorted(a) == sorted(b) and len(a) == 24
        for rel in a:
            if rel.endswith(".zarr"):
                same(read_zarr(str(a[rel])), read_zarr(str(b[rel])))
            elif rel.endswith(".tif"):
                same(read_tiff(str(a[rel])), read_tiff(str(b[rel])))
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _results(root: Path) -> dict[str, Path]:
    """the DSR files and MIPs, the stitched volumes and their MIPs"""
    out = {}
    for sub in ("DSR", "DSR/MIPs", "matlab_stitch", "matlab_stitch/MIPs"):
        for p in sorted((root / sub).glob("*")):
            if p.suffix in (".tif", ".zarr"):
                out[f"{sub}/{p.name}"] = p
    return out


def test_stitch_prefix_leaves_out_39_characters():
    name = (
        "Scan_Iter_0000_0000_CamA_ch0_CAM1_stack0000_488nm_0000000msec_0106060251msecAbs_000x_003y"
    )
    name += "_000z_0000t"
    assert A._stitch_prefix(name) == name[: name.index("_0106060251")]
    assert A._stitch_prefix("short") == ""


def test_more_image_lists_than_datasets_turn_stitching_off(tmp_path):
    data, csv = two_tiles(tmp_path)
    with pytest.warns(UserWarning, match="does not match that of the data paths"):
        run(data, stitch=True, image_list_fullpaths=[csv, csv], axis_order="-x,y,z")
    assert not os.path.exists(stitched(data)) and os.path.isfile(dsr_of(tile_fn(data)))


def test_stitching_gets_the_second_save_16bit(tmp_path, strings):
    data, csv = two_tiles(tmp_path)
    run(data, stitch=True, image_list_fullpaths=[csv], axis_order="-x,y,z",
        save_16bit=(True, False), edge_artifacts=0)  # fmt: skip
    deskew = [x for x in strings if x.startswith("XR_deskewRotateFrame(")]
    stitch = [x for x in strings if x.startswith("XR_matlab_stitching_wrapper(")]
    assert A.task_of(deskew[0]).kwargs["save_16bit"] is True
    assert A.task_of(stitch[0]).kwargs["save_16bit"] is False


def test_scalar_save16bit_is_for_both_steps(tmp_path, strings):
    """(AutomaticProcessingTest/scalarSave16bitIsForBothSteps) one save16bit value is for both
    steps (the stitching string took its second, an index error, until e3fbccc)"""
    data, csv = two_tiles(tmp_path)
    run(data, stitch=True, image_list_fullpaths=[csv], axis_order="-x,y,z", save_16bit=False,
        edge_artifacts=0)  # fmt: skip
    stitch = [x for x in strings if x.startswith("XR_matlab_stitching_wrapper(")]
    assert stitch and A.task_of(stitch[0]).kwargs["save_16bit"] is False
    assert read_tiff(dsr_of(tile_fn(data))).dtype == np.float32


def test_local_stitching_without_result_is_tried_once(tmp_path, monkeypatch):
    """(AutomaticProcessingTest/localStitchingWithoutResultIsTriedOnce) locally a try counts once
    the dataset's files are deskewed, so that a stitching that makes no result ends (it was
    called again in every round until e3fbccc)"""
    data, csv = two_tiles(tmp_path)
    stitches = []
    real = A._State._run_here

    def spy(self, func_str):
        if func_str.startswith("XR_matlab_stitching_wrapper("):
            stitches.append(func_str)
            return None
        return real(self, func_str)

    monkeypatch.setattr(A._State, "_run_here", spy)
    run(data, stitch=True, image_list_fullpaths=[csv], axis_order="-x,y,z")
    # (after each file's deskew; the second one counts)
    assert len(stitches) == 2


def test_local_run_ends_when_every_deskew_is_given_up(tmp_path, monkeypatch):
    """(AutomaticProcessingTest/localRunEndsWhenEveryDeskewIsGivenUp) locally a file's stitching
    waits for its deskewed tile; when every deskew was given up without an error (a spy that
    makes no result), no stitching try was counted and the run never ended (until f7e6b71): a
    file whose deskew is given up gives up its stitching. The spy stops a run stuck in its loop"""
    data, csv = two_tiles(tmp_path)
    deskews, stitches = [], []

    def spy(self, func_str):
        if func_str.startswith("XR_matlab_stitching_wrapper("):
            stitches.append(func_str)
        elif func_str.startswith("XR_deskewRotateFrame("):
            deskews.append(func_str)
            if len(deskews) > 12:
                raise RuntimeError("the run did not end")
        return None

    monkeypatch.setattr(A._State, "_run_here", spy)
    monkeypatch.setattr(A, "_wait_for_files", lambda groups, wait_time: None)
    run(
        data,
        stitch=True,
        image_list_fullpaths=[csv],
        axis_order="-x,y,z",
        max_trial_num=2,
        unit_wait_time=0,
    )
    # (each file's deskew twice, then given up, and no stitching)
    assert len(deskews) == 4
    assert stitches == []


@pytest.mark.parametrize("clust", [True, False])
@pytest.mark.parametrize("what", ["missed", "removed", "with_result"])
def test_a_raw_file_that_is_not_there(tmp_path, fake_slurm, monkeypatch, capsys, what, clust):
    """missed by one look, removed without its result (given up after the time for late files, with
    one warning), and removed with its result there (nothing waits, nothing is said)"""
    data = tmp_path / "data"
    fns = [tile_fn(data, yi=k) for k in (0, 1)]
    for fn in fns:
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        synth.write_tiff(fn, np.zeros(SMALL, np.uint16))
    waits, looks, real, real_file = [], [], A._exist, A._State._file
    for k, fn in enumerate(fns, 1):
        for j in (1000, 1001):
            fake_slurm.set_job_states(f"{j}_{k}", ["R", "done"], [dsr_of(fn)])

    def exist(path):
        if what == "missed" and path == fns[1]:
            looks.append(path)
            return len(looks) > 1 and real(path)
        return real(path)

    def file(self, f):
        if what != "missed" and os.path.exists(fns[1]):
            os.remove(fns[1])
            if what == "with_result":
                os.makedirs(os.path.dirname(dsr_of(fns[1])), exist_ok=True)
                Path(dsr_of(fns[1])).touch()
        return real_file(self, f)

    def wait(groups, t):
        waits.append(t)
        assert len(waits) < 100, "the run did not end"

    monkeypatch.setattr(A, "_exist", exist)
    monkeypatch.setattr(A._State, "_file", file)
    monkeypatch.setattr(A, "_wait_for_files", wait)
    monkeypatch.setattr(jfiles, "_clock", lambda: sum(waits))
    n = datasets.failed_calls()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always", single.SingleJobWarning)
        if clust:
            cluster(dp(data), tmp_path / "logs")
        else:
            run(dp(data))
    # (a run without all of its results: pk5d ends with 1, parity row TL1)
    said = [str(w.message) for w in record if "not made" in str(w.message)]
    assert datasets.failed_calls() - n == len(said) == (what == "removed")
    assert all(f"1 result not made: {Path(fns[1]).stem}" in x for x in said)
    lines = [x for x in capsys.readouterr().err.splitlines() if "is given up" in x]
    assert os.path.exists(dsr_of(fns[0]))
    if what == "removed":
        assert jfiles.LATE_FILE_TIME <= sum(waits) <= jfiles.LATE_FILE_TIME + 30
        assert len(lines) == 1 and os.path.basename(fns[1]) in lines[0]
        assert os.path.basename(fns[0]) not in lines[0]
    else:
        assert os.path.exists(dsr_of(fns[1])) and not lines and sum(waits) <= 30


def test_a_removed_raw_file_whose_job_runs_is_waited_for(tmp_path, fake_slurm, monkeypatch, capsys):
    """the job read the file before it went, and makes its result after more than the time for late
    files"""
    data = tmp_path / "data"
    fns = [tile_fn(data, yi=k) for k in (0, 1)]
    for fn in fns:
        os.makedirs(os.path.dirname(fn), exist_ok=True)
        synth.write_tiff(fn, np.zeros(SMALL, np.uint16))
    fake_slurm.set_job_states("1000_1", ["R", "done"], [dsr_of(fns[0])])
    fake_slurm.set_job_states("1001_2", ["R"])
    waits = []

    def wait(groups, t):
        waits.append(t)
        assert len(waits) < 200, "the run did not end"
        if len(waits) == 1:
            os.remove(fns[1])
        if sum(waits) > jfiles.LATE_FILE_TIME + 30:
            Path(dsr_of(fns[1])).touch()

    monkeypatch.setattr(A, "_wait_for_files", wait)
    monkeypatch.setattr(jfiles, "_clock", lambda: sum(waits))
    cluster(dp(data), tmp_path / "logs")
    assert sum(waits) > jfiles.LATE_FILE_TIME and os.path.exists(dsr_of(fns[1]))
    assert "is given up" not in capsys.readouterr().err


def test_two_missed_looks_apart_do_not_give_a_raw_file_up(tmp_path, monkeypatch, capsys):
    """another process makes the file, and the second look at it that fails comes 150 s after the
    first, after it was seen"""
    data = tmp_path / "data"
    fn = tile_fn(data, yi=0)
    os.makedirs(os.path.dirname(fn), exist_ok=True)
    synth.write_tiff(fn, np.zeros(SMALL, np.uint16))
    marker = Path(dsr_of(fn)[:-4] + ".tmp")
    marker.parent.mkdir(parents=True)
    marker.touch()
    waits, failed, real = [], [], A._exist

    def exist(path):
        if path == slash_path(fn) and (not failed or (sum(waits) >= 150 and len(failed) < 2)):
            failed.append(sum(waits))
            return False
        return real(path)

    def wait(groups, t):
        waits.append(10)
        assert len(waits) < 100, "the run did not end"
        if len(waits) == 20:
            marker.unlink()

    monkeypatch.setattr(A, "_exist", exist)
    monkeypatch.setattr(A, "_wait_for_files", wait)
    monkeypatch.setattr(jfiles, "_clock", lambda: sum(waits))
    run(dp(data))
    assert failed[1] - failed[0] > jfiles.LATE_FILE_TIME and len(waits) >= 20
    assert os.path.exists(dsr_of(fn)) and "is given up" not in capsys.readouterr().err


@pytest.mark.parametrize("late", [None, "late", "unseen"], ids=["removed", "late", "unseen"])
def test_local_run_ends_when_a_deskewed_tile_is_removed(tmp_path, monkeypatch, capsys, late):
    """the DSR files are gone between their deskew and the stitching: the run ends without it and
    names them (it waited for the tiles for ever, as their deskew is done); tiles that are there
    again after 60 s (shared storage), or that only exist() misses for longer, are stitched"""
    data, csv = two_tiles(tmp_path)
    real, stitches, waits = A._State._deskewed, [], []
    run_here = A._State._run_here

    def deskewed(self, ds_full, dsr_full):
        there = real(self, ds_full, dsr_full)
        if there and not waits and late != "unseen":
            os.rename(dsr_full, f"{dsr_full}.away")
        return there

    def spy(self, func_str):
        if func_str.startswith("XR_matlab_stitching_wrapper("):
            stitches.append(func_str)
            os.makedirs(stitched(data), exist_ok=True)
            return None
        return run_here(self, func_str)

    def wait(groups, t):
        waits.append(t)
        assert len(waits) < 20, "the run did not end"
        if late == "late" and sum(waits) == 60:
            for fn in os.listdir(f"{data}DSR"):
                os.rename(f"{data}DSR/{fn}", f"{data}DSR/{fn.removesuffix('.away')}")

    def exist(path):
        if late == "unseen" and "/DSR/" in path and sum(waits) < 180:
            return False
        return real_exist(path)

    real_exist = A._exist
    monkeypatch.setattr(A, "_exist", exist)
    monkeypatch.setattr(jfiles, "_clock", lambda: sum(waits))
    monkeypatch.setattr(A._State, "_deskewed", deskewed)
    monkeypatch.setattr(A._State, "_run_here", spy)
    monkeypatch.setattr(A, "_wait_for_files", wait)
    run(data, stitch=True, image_list_fullpaths=[csv], axis_order="-x,y,z", max_trial_num=2)
    err = capsys.readouterr().err
    if late:
        assert len(stitches) == 1 and "is given up" not in err
        return
    assert stitches == [] and not os.listdir(f"{data}matlab_stitch")
    assert sum(waits) == jfiles.LATE_FILE_TIME
    lines = [x for x in err.splitlines() if "is given up" in x]
    assert len(lines) == 2
    for k, line in enumerate(lines):
        fn = tile_fn(data, yi=k)
        assert os.path.basename(fn) in line and os.path.basename(dsr_of(fn)) in line


@pytest.mark.parametrize("k", [0, 1])
def test_local_run_without_one_of_two_tiles_names_the_result_not_made(
    tmp_path, monkeypatch, capsys, k
):
    """(parity row PL3) one of the volume's two deskewed tiles is removed: the other's file runs
    the stitching, which makes nothing, and the end of the run says so"""
    data, csv = two_tiles(tmp_path)
    want, real, waits = dsr_of(tile_fn(data, yi=k)), A._State._deskewed, []

    def deskewed(self, ds_full, dsr_full):
        there = real(self, ds_full, dsr_full)
        if there and os.path.basename(dsr_full) == os.path.basename(want):
            os.remove(dsr_full)
        return there

    def wait(groups, t):
        waits.append(t)
        assert len(waits) < 20, "the run did not end"

    monkeypatch.setattr(A._State, "_deskewed", deskewed)
    monkeypatch.setattr(A, "_wait_for_files", wait)
    monkeypatch.setattr(jfiles, "_clock", lambda: sum(waits))
    run(data, stitch=True, image_list_fullpaths=[csv], axis_order="-x,y,z", max_trial_num=2)
    out = capsys.readouterr().out
    assert not os.path.exists(stitched(data))
    assert out.count("The processing ends: 1 result not made: ") == 1 and ".err" not in out


def test_the_result_is_found_with_any_msec_field(tmp_path, strings):
    """(AutomaticProcessingTest/clusterModeFindsTheResultOfTilesWithOtherMsecFields, here
    locally) a stitched volume has its first tile's msec field, which another file of the
    volume may not have: the look for the result takes any (until e3fbccc each file looked for
    its own)"""
    data, csv = two_tiles(tmp_path)
    names = [os.path.basename(tile_fn(data, yi=k))[:-4] for k in (0, 1)]
    text = Path(csv).read_bytes()
    os.makedirs(f"{data}DSR")
    for k, n in enumerate(names):
        new = n.replace("_0000000msec_", f"_{5000 + 1000 * k:07d}msec_")
        os.rename(f"{data}{n}.tif", f"{data}{new}.tif")
        text = text.replace(n.encode(), new.encode())
        Path(f"{data}DSR/{new}.tif").touch()
    Path(csv).write_bytes(text)
    os.makedirs(stitched(data).replace("_0000000msec_", "_0005000msec_"))
    run(data, stitch=True, image_list_fullpaths=[csv], axis_order="-x,y,z")
    assert not [x for x in strings if x.startswith("XR_matlab_stitching_wrapper(")]


def test_a_stitched_result_removes_its_marker(tmp_path):
    """the stitched result's marker is MATLAB's <name>..tmp"""
    data, csv = two_tiles(tmp_path)
    os.makedirs(f"{data}matlab_stitch")
    fn = stitched(data)
    os.mkdir(fn)
    marker = fn[:-4] + ".tmp"
    assert marker.endswith("Abs..tmp")
    Path(marker).touch()
    run(data, stitch=True, image_list_fullpaths=[csv], axis_order="-x,y,z")
    assert not os.path.exists(marker)


def test_local_tries_end_a_file_without_result(tmp_path, monkeypatch):
    """a file whose deskew makes no result is tried max_trial_num times, 30 s apart (its own
    .tmp marker made older at each wait, so that it doesn't count as another process's)"""
    data = tmp_path / "data"
    fns = small_tiles(data, 1)
    marker = f"{data}/DSR/{os.path.basename(fns[0])[:-4]}.tmp"
    runs, waits = [], []

    def wait(groups, t):
        waits.append(t)
        os.utime(marker, (1, 1))

    monkeypatch.setattr(A._State, "_run_here", lambda self, s: runs.append(s))
    monkeypatch.setattr(jfiles, "wait_for_files", wait)
    run(dp(data), max_trial_num=3)
    assert len(runs) == 3 and waits == [30.0, 30.0]


class _PoorDeskews:
    """a run on a virtual clock (``_Acquisition``) whose deskews end without a result and without
    an error in the first ``fails[fn]`` tries of raw file ``fn``. Its stitching makes the volume of
    a data path if all its tiles are deskewed; ``at``: the minute when another process makes the
    deskewed tiles that are missing; ``age``: the raw files' age at the start (min)"""

    def __init__(self, monkeypatch, fails, *, at=None, age=2):
        self.acq, self.fails = _Acquisition(monkeypatch), fails
        self.tries = {fn: [] for fn in fails}
        self.datas = list(dict.fromkeys(os.path.dirname(fn) for fn in fails))
        for fn in fails:
            self.acq.add(-age, fn)
        real, come = A._State._run_here, self.acq._come

        def here(state, func_str):
            if func_str.startswith("XR_matlab_stitching_wrapper("):
                data = next(d for d in self.datas if f"{slash_path(d)}/" in func_str)
                if all(os.path.isfile(dsr_of(f)) for f in fails if os.path.dirname(f) == data):
                    os.makedirs(stitched(data), exist_ok=True)
                return
            fn = next(f for f in fails if slash_path(f) in func_str)
            self.tries[fn].append(self.acq.t)
            if len(self.tries[fn]) > fails[fn]:
                real(state, func_str)

        def another_makes_them():
            come()
            for fn in fails:
                if at is not None and self.acq.t >= at and not os.path.exists(dsr_of(fn)):
                    Path(dsr_of(fn)).touch()

        monkeypatch.setattr(A._State, "_run_here", here)
        monkeypatch.setattr(self.acq, "_come", another_makes_them)

    def run(self, stitch=True, **kw):
        if stitch:  # (the stitching above reads no list: they only have to be there)
            lists = [f"{d}.csv" for d in self.datas]
            for csv in lists:
                Path(csv).touch()
            kw = {"stitch": True, "image_list_fullpaths": lists, **kw}
        self.acq._come()
        run([dp(d) for d in self.datas], **{"streaming": True, **kw})

    def made(self):
        return [os.path.isdir(stitched(d)) for d in self.datas]


def _missing(out: str) -> int:
    """the number of results not made that the end of a run names"""
    m = re.search(r"The processing ends: (\d+) results? not made", out)
    return int(m[1]) if m else 0


def _good_and_poor(tmp_path, layout) -> list[str]:
    """two raw files: of two data paths, or two tiles of one volume"""
    if layout == "two data paths":
        return [tile_fn(tmp_path / d) for d in ("first", "second")]
    return [tile_fn(tmp_path / "data", yi=k) for k in (0, 1)]


LAYOUTS = pytest.mark.parametrize("layout", ["two data paths", "two tiles"])


@LAYOUTS
@pytest.mark.parametrize("stitch", [False, True], ids=["deskew only", "stitch"])
@pytest.mark.parametrize("later", [False, True], ids=["never there", "there later"])
def test_streaming_tries_a_deskew_without_result_max_trial_num_times(
    tmp_path, monkeypatch, capsys, later, stitch, layout
):
    """(parity row PL3) while streaming the rounds go on until no file comes any more, and a
    deskew that ended without a result and without an error was run again in them, as in MATLAB,
    about once a minute until the end. It has max_trial_num tries; the other file is made, and
    the end of the run names what is missing. A result that another process makes later still
    counts, and is stitched, though the stitching was given up for want of it"""
    good, poor = _good_and_poor(tmp_path, layout)
    p = _PoorDeskews(monkeypatch, {good: 0, poor: 99}, at=7 if later else None)
    p.run(stitch, max_trial_num=3)
    assert [len(t) for t in p.tries.values()] == [1, 3], p.tries
    said = capsys.readouterr()
    assert said.err.count("is given up") == stitch, said.err
    assert _missing(said.out) == (0 if later else 1 + stitch), said.out
    if stitch:
        assert p.made() == ([True, later] if layout == "two data paths" else [later])


@LAYOUTS
@pytest.mark.parametrize("streaming", [False, True], ids=["files there", "streaming"])
def test_a_tile_made_by_a_later_try_is_stitched(tmp_path, monkeypatch, capsys, streaming, layout):
    """(parity row PL3) the second tile's first deskew makes no result, its second one does. The
    stitching of the first tile set the tries to 1 for the rest of the call, as in MATLAB, so
    that the second tile's stitching was given up after its first try"""
    good, poor = _good_and_poor(tmp_path, layout)
    p = _PoorDeskews(monkeypatch, {good: 0, poor: 1})
    p.run(streaming=streaming, max_trial_num=3)
    assert [len(t) for t in p.tries.values()] == [1, 2], p.tries
    said = capsys.readouterr()
    assert "is given up" not in said.err and _missing(said.out) == 0, said
    assert all(p.made())


@LAYOUTS
@pytest.mark.parametrize("n", [0, 1, 4])
def test_a_streaming_run_ends_after_all_tries(tmp_path, monkeypatch, capsys, n, layout):
    """(parity row PL3) with files that are old at the start, so that the run waits for no other,
    and one idle round: it ended before the tries were used up, once a file was stitched"""
    good, poor = _good_and_poor(tmp_path, layout)
    p = _PoorDeskews(monkeypatch, {good: 0, poor: 99}, age=20)
    p.run(max_trial_num=n, max_wait_loop_num=1)
    assert [len(t) for t in p.tries.values()] == [min(n, 1), n], p.tries
    paths = layout == "two data paths"
    # (without a try nothing is made: two deskewed tiles, and a stitched volume a data path)
    assert _missing(capsys.readouterr().out) == (2 if n else 3 + paths)


@POSIX
@pytest.mark.parametrize("what", ["deskew", "stitch"])
def test_a_last_try_that_ends_within_a_round_is_counted(
    tmp_path, fake_slurm, monkeypatch, capsys, what
):
    """the job writes its result and ends between the round's look and the check of its job: it
    is not reported as not made, nor submitted again"""
    data, csv = two_tiles(tmp_path)
    tiles = [dsr_of(tile_fn(data, yi=k)) for k in (0, 1)]
    if what == "stitch":
        os.makedirs(f"{data}DSR")
        for fn in tiles:
            Path(fn).touch()
    real = single.check_single_job_status

    def status(*a, **kw):
        if what == "deskew":
            for fn in tiles:
                Path(fn).touch()
        else:
            os.makedirs(stitched(data), exist_ok=True)
        return real(*a, **kw)

    monkeypatch.setattr(single, "check_single_job_status", status)
    monkeypatch.setattr(jfiles, "wait_for_files", lambda g, t: False)
    kw = {"stitch": True, "image_list_fullpaths": [csv]} if what == "stitch" else {}
    cluster(data, tmp_path / "logs", max_trial_num=1, master_compute=False, **kw)
    assert fake_slurm.call_count("sbatch") == (1 if what == "stitch" else 2)
    assert "not made" not in capsys.readouterr().out


@POSIX
def test_a_pending_last_try_is_waited_for(tmp_path, fake_slurm, monkeypatch):
    fns = small_tiles(tmp_path / "data", 1)
    fake_slurm.set_job_states("1000_1", ["PD", "PD", "R", "done"], [dsr_of(fns[0])])
    monkeypatch.setattr(jfiles, "_pause", lambda t: None)
    cluster(dp(tmp_path / "data"), tmp_path / "logs", max_trial_num=1)
    assert fake_slurm.call_count("sbatch") == 1
    checks = [c for c in fake_slurm.history() if c.startswith("squeue") and "1000_1" in c]
    assert len(checks) >= 3, "The pending job of the last try was not waited for."


def test_a_data_path_without_separator(tmp_path):
    data = tmp_path / "data"
    small_tiles(data, 1)
    run(str(data))
    assert os.path.isfile(dsr_of(tile_fn(data)))
