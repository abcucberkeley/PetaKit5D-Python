"""'/' as the separator in every path the port builds, stores, writes or returns (parity row F10).

On Windows, paths given with '\\' (as ``str(tmp_path)`` gives them there) reach the wrappers and
the files they write, and the wrappers' results, have '/'. On Linux and macOS the same tests
give their paths with '/' and check the same things, so they run everywhere; what is specific
to Windows runs on GitHub's Windows jobs. The parameter layer's rule is also tested with the
Windows branch forced (``core.paths._IS_PC``) on any system.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from petakit5d.core import paths
from petakit5d.params import Param, Registry
from petakit5d.params import spec as S

WINDOWS = sys.platform.startswith("win")

# ---------------------------------------------------------------------------------------------
# the parameter layer: paths given with '\\' reach the function with '/'
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "dataPath", "dataPaths", "resultDirName", "DSRDirName", "jobLogDir", "tmpDir",
        "inputFullpaths", "outputFullpath", "zarrFilename", "tiffFullpaths", "tileFns",
        "stitchInfoFullpath", "imageListFullpaths", "FFImagePaths", "configFile", "condDir",
        "ResultsPath", "FileName", "LSImageCh1", "PSFs", "aname", "source", "dest", "fnout",
        "imgFullpath_1", "imgFullpath_2", "rt", "ProcessedTracks", "RotatedTracks",
        "BackgroundCh1", "BackgroundCh4",
    ],
)  # fmt: skip
def test_path_parameters_by_name(name):
    assert S.is_path_param(name)


@pytest.mark.parametrize(
    "name",
    [
        "channelPatterns", "ChannelPatterns", "processFunPath", "BashLaunchStr", "MCCMasterStr",
        "SlurmParam", "tilePatterns", "axisOrder", "uuid", "sourceStr", "prefix",
    ],
)  # fmt: skip
def test_other_parameters_are_not_paths(name):
    assert not S.is_path_param(name)


def test_function_files_of_process_fun_path_get_slashes_on_windows(monkeypatch):
    """processFunPath holds function files (.mat, .txt: paths) or function texts (MATLAB code,
    an import path, a JSON record: not paths); only the files are slashed"""
    monkeypatch.setattr(paths, "_IS_PC", True)
    given = ("C:\\f\\ff.mat", "C:\\f\\f.TXT", "@(x) x.^2 \\ 2", "pkg.mod:fun", "fun\\not_a_file",
             '{"func": "pkg.mod:fun", "args": ["a\\\\b"]}', "")  # fmt: skip
    want = ("C:/f/ff.mat", "C:/f/f.TXT", *given[2:])
    assert S.slash_param("processFunPath", given) == want
    assert S.slash_param("processFunPath", (given[:2], given[2:4])) == (want[:2], want[2:4])
    assert S.slash_param("channelPatterns", ("a\\d",)) == ("a\\d",)
    assert S.slash_param("dataPaths", "C:\\d") == "C:/d"
    monkeypatch.setattr(paths, "_IS_PC", False)
    assert S.slash_param("processFunPath", given) == given


def test_slash_texts_changes_only_texts(monkeypatch):
    monkeypatch.setattr(paths, "_IS_PC", True)
    assert S.slash_texts("C:\\a\\b") == "C:/a/b"
    assert S.slash_texts(("C:\\a", ("D:\\b", 1), None)) == ("C:/a", ("D:/b", 1), None)
    for v in (True, 3, None, 2.5):
        assert S.slash_texts(v) is v
    a = np.zeros(3)
    assert S.slash_texts(a) is a
    monkeypatch.setattr(paths, "_IS_PC", False)
    assert S.slash_texts("a\\b") == "a\\b"


def _probe():
    reg = Registry()
    calls = []

    @reg.register(
        "pkpy_path_probe",
        Param("dataPaths", "@(x) ischar(x) || iscell(x)", "Dataset folders."),
        Param("resultDirName", "@ischar", "Result folder."),
        Param("channelPatterns", "@iscell", "Channel patterns (text, may be expressions)."),
        Param("largeFile", "@islogical", "A flag of a path-like name."),
    )
    def probe(data_paths, *, result_dir_name="out", channel_patterns=("CamA",), large_file=False):
        calls.append(
            {"data_paths": data_paths, "result_dir_name": result_dir_name,
             "channel_patterns": channel_patterns, "large_file": large_file}
        )  # fmt: skip
        return calls[-1]

    return reg.find("pkpy_path_probe"), calls


@pytest.mark.parametrize("pc", [True, False])
def test_given_paths_reach_the_function_with_slashes_on_windows(monkeypatch, pc):
    """the three ways in (snake_case, MATLAB names, command line) convert the path parameters
    on Windows (forced here), nothing else; elsewhere every value arrives as given"""
    monkeypatch.setattr(paths, "_IS_PC", pc)
    spec, calls = _probe()
    given = ("C:\\data\\a\\", "\\\\srv\\share\\b")
    rx = "Cam\\w_ch0"
    spec.wrapper(given, result_dir_name="sub\\DS", channel_patterns=(rx,), large_file=True)
    spec.call_matlab(list(given), "resultDirName", "sub\\DS", "channelPatterns", [rx])
    spec.call_strings(["C:\\data\\a\\", "resultDirName", "sub\\DS"])
    if pc:
        want = ("C:/data/a/", "//srv/share/b")
        assert [c["data_paths"] for c in calls] == [want, want, "C:/data/a/"]
        assert [c["result_dir_name"] for c in calls] == ["sub/DS"] * 3
    else:
        assert [c["data_paths"] for c in calls] == [given, given, "C:\\data\\a\\"]
        assert [c["result_dir_name"] for c in calls] == ["sub\\DS"] * 3
    assert calls[0]["channel_patterns"] == (rx,) and calls[1]["channel_patterns"] == (rx,)
    assert calls[0]["large_file"] is True


def test_job_framework_takes_its_paths_with_slashes_on_windows(monkeypatch):
    """(Windows rules forced) the input and output paths and the job log and temporary folders
    the framework records and writes"""
    from petakit5d.jobs import framework

    monkeypatch.setattr(paths, "_IS_PC", True)
    ins, outs, _ = framework._as_lists(["C:\\a\\in.tif", ("D:\\b", "E:\\c")], "C:\\o\\x", "echo")
    assert ins == ["C:/a/in.tif", ["D:/b", "E:/c"]] and outs == ["C:/o/x"]
    s = {p.python: p.default for p in framework.RUN_TASKS_PARAMS}
    s.update(job_log_dir="C:\\logs\\", tmp_dir="\\\\srv\\tmp")
    d = framework._derived_settings(s)
    assert (d["job_log_dir"], d["tmp_dir"]) == ("C:/logs/", "//srv/tmp")
    monkeypatch.setattr(paths, "_IS_PC", False)
    ins, outs, _ = framework._as_lists(["C:\\a\\in.tif"], ["C:\\o\\x"], "echo")
    assert ins == ["C:\\a\\in.tif"] and outs == ["C:\\o\\x"]


def test_task_metrics_replace_backslashes_on_every_system_as_matlab(tmp_path):
    """MATLAB's task metrics turn '\\' into '/' on every system (task_metrics_run,
    read_task_metrics), and so does the port: F10 changes nothing on Linux and macOS"""
    from petakit5d.jobs import metrics

    run = tmp_path / "logs" / "run"
    run.mkdir(parents=True)
    (run / "run.ndjson").write_text("{}\n")
    # (the run folder given with '\\' separators finds the folder of '/' on every system)
    given = str(run).replace("/", "\\")
    assert metrics._find_run_dirs(given) == [str(run).replace("\\", "/") + "/"]


_MOVIE = {"source": "C:\\ex\\ch1\\", "channels": ["C:\\ex\\ch1\\"], "date": None,
          "framerate": 1.0, "imagesize": [4, 5, 3], "movieLength": 1.0, "markers": ["gfp"],
          "framePaths": [["C:\\ex\\ch1\\a.tif"]], "maskPaths": ["C:\\ex\\m.tif"]}  # fmt: skip


@pytest.mark.parametrize("pc", [True, False])
def test_movie_paths_from_matlab(monkeypatch, pc):
    """a movie read from MATLAB's struct: its paths with '/' under Windows' rules (on Windows,
    and forced elsewhere), as given under the others ('\\' is a character of file names there)"""
    from petakit5d.detection.condition import Movie

    monkeypatch.setattr(paths, "_IS_PC", pc)
    m = Movie.from_matlab(_MOVIE)
    if pc:
        assert m.source == "C:/ex/ch1/" and m.channels == ["C:/ex/ch1/"]
        assert m.frame_paths == [["C:/ex/ch1/a.tif"]] and m.mask_paths == ["C:/ex/m.tif"]
    else:
        assert m.source == "C:\\ex\\ch1\\" and m.frame_paths == [["C:\\ex\\ch1\\a.tif"]]
    assert m.markers == ["gfp"]


@pytest.mark.parametrize("pc", [True, False])
def test_tile_lists_read_from_matlab_files(tmp_path, monkeypatch, pc):
    """the tiles of a block information file MATLAB wrote on Windows: with '/' under Windows'
    rules (on Windows, and forced elsewhere), as written under the others"""
    from petakit5d.io import write_mat
    from petakit5d.stitch import block, distance

    tiles = ["C:\\t\\a.zarr", "C:\\t\\b.zarr"]
    cells = np.empty((2, 1), dtype=object)
    cells[0, 0], cells[1, 0] = tiles
    fn = str(tmp_path / "block_info.mat")
    write_mat(fn, {"tileFns": cells, "overlap_matrix": np.zeros((2, 2), dtype=bool),
                   "ol_region_cell": np.empty((2, 2), dtype=object),
                   "overlap_map_mat": np.zeros((0, 2))})  # fmt: skip
    monkeypatch.setattr(paths, "_IS_PC", pc)
    want = ["C:/t/a.zarr", "C:/t/b.zarr"] if pc else tiles
    assert block._tile_fns_from_info(fn) == want
    # (the module's cache of the last file read, emptied for this test only)
    monkeypatch.setattr(distance, "_BLOCK_INFO", [None, None, None, None])
    assert distance._read_block_info(fn)["tileFns"] == want


def test_a_subset_folder_on_a_missing_root_raises(monkeypatch):
    """(a pre-existing bug) the subset folder's walk up to an existing folder stops at a root
    that doesn't exist (a missing drive or share, where dirname gives the path itself) and
    makedirs' error is raised, as MATLAB's mkdir errors; it used to loop forever"""
    from petakit5d.detection import run

    def no_folder(p, exist_ok=False):
        raise FileNotFoundError(3, "The system cannot find the path specified", p)

    monkeypatch.setattr(run.os.path, "isdir", lambda p: False)
    monkeypatch.setattr(run.os, "makedirs", no_folder)
    with pytest.raises(FileNotFoundError):
        run._subset_dir("/missing_root/movie/Analysis/")


def test_the_camera_search_takes_the_platforms_rules(monkeypatch):
    """the settings walk of point detection asks for Windows' rules by the platform, not by
    the separator (core.paths.filesep is '/' on every system); the file it finds is only read"""
    from petakit5d.detection import run

    tree = {"C:\\": ["data"], "C:\\data": ["Z_Settings.txt", "ch1"], "C:\\data\\ch1": ["a.tif"]}
    monkeypatch.setattr(paths, "_IS_PC", True)
    got = run._settings_file("C:/data/ch1/", listdir=tree.get)
    assert got == "C:\\data\\Z_Settings.txt"


# ---------------------------------------------------------------------------------------------
# wrappers with native paths (with '\\' on Windows): what they write and return has '/'
# ---------------------------------------------------------------------------------------------

_TEXT = {".txt", ".json", ".csv", ".xml", ".ndjson", ".log", ".out", ".err", ".m"}


def _texts(x):
    """the texts in a value read from a .mat file"""
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _texts(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _texts(v)
    elif isinstance(x, np.ndarray) and x.dtype == object:
        for v in x.reshape(-1):
            yield from _texts(v)
    elif isinstance(x, np.ndarray) and x.dtype.kind == "U":
        for v in x.reshape(-1):
            yield str(v)
    elif hasattr(x, "__dict__"):
        yield from _texts(vars(x))


def _files(root: Path) -> dict[str, int]:
    out = {}
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if not d.endswith((".zarr", ".n5"))]
        for f in fns:
            p = os.path.join(dp, f)
            out[p] = os.stat(p).st_mtime_ns
    return out


def backslashes_written(root: Path, before: dict[str, int]) -> list[str]:
    """the files under root written since ``before`` (new or changed) whose texts hold a '\\':
    text files as they are, .mat files by the texts they hold"""
    from petakit5d.io import read_mat

    hits = []
    for p, t in sorted(_files(root).items()):
        if before.get(p) == t:
            continue
        ext = os.path.splitext(p)[1].lower()
        if ext in _TEXT:
            text = Path(p).read_text(encoding="utf-8", errors="replace")
            # (JSON writes '\\' as '\\\\')
            if "\\" in text:
                hits.append(f"{p}: {text[max(0, text.find(chr(92)) - 60) :][:120]!r}")
        elif ext == ".mat":
            bad = [s for s in _texts(read_mat(p)) if "\\" in s]
            if bad:
                hits.append(f"{p}: {bad[:3]!r}")
    return hits


def native(path) -> str:
    """a folder as Windows' own functions give it ('\\'), elsewhere as it is"""
    return str(path)


def test_tiff_to_zarr_dataset_with_native_paths(tmp_path):
    """a conversion: the dataset folder as Windows gives it; parameters.mat and .json and the
    results have '/'"""
    from petakit5d.io import convert, read_zarr
    from petakit5d.testing import synth

    data = tmp_path / "d"
    data.mkdir()
    names = [f"Scan_Iter_0000_Cam{c}_ch0_CAM1_stack0000_488nm_0000000msec" for c in "AB"]
    vols = [synth.CounterRNG(3, n).integers(1, 1000, (6, 20, 18)).astype(np.uint16) for n in names]
    for n, v in zip(names, vols, strict=True):
        synth.write_tiff(data / f"{n}.tif", v)
    before = _files(tmp_path)
    given = native(data) + os.sep
    assert WINDOWS == ("\\" in given)
    convert.tiff_to_zarr_dataset(
        given, channel_patterns=("CamA_ch0", "CamB_ch0"), block_size=(4, 16, 16),
        parse_cluster=False,
    )  # fmt: skip
    out = data / "zarr"
    for n, v in zip(names, vols, strict=True):
        np.testing.assert_array_equal(read_zarr(str(out / f"{n}.zarr")), v)
    pj = json.loads((out / "parameters.json").read_text())
    assert pj["dataPaths"] in (paths.slash_path(given), [paths.slash_path(given)])
    assert backslashes_written(tmp_path, before) == []


def test_stitch_dataset_with_native_tile_list(tmp_path):
    """a stitch: the data folder and the image list as Windows gives them; the stitch and block
    information, the parameters files and the result have '/'"""
    from petakit5d.io import read_zarr
    from petakit5d.stitch import dataset as SD
    from petakit5d.testing.synth import CounterRNG, cut_tiles, write_stitch_tiles

    px = 0.108
    gt = CounterRNG(1, "gt").integers(1000, 60000, (16, 50, 60)).astype(np.uint16)
    starts = [(0, 0, 0), (0, 18, 0), (0, 0, 24), (0, 18, 24)]
    tiles = cut_tiles(gt, starts, (16, 32, 36), (px, px, px), None, None)
    csv = write_stitch_tiles(str(tmp_path), tiles)[1]
    before = _files(tmp_path)
    SD.stitch_dataset(
        native(tmp_path) + os.sep, native(csv), dsr=True, resample_type="isotropic",
        xy_pixel_size=px, axis_order="x,y,z", xcorr_shift=False, channel_patterns=("CamA_ch0",),
        primary_ch="CamA_ch0", parse_cluster=False, blend_method="none",
    )  # fmt: skip
    (res,) = list((tmp_path / "matlab_stitch").glob("*.zarr"))
    np.testing.assert_array_equal(read_zarr(str(res))[:16, :50, :60], gt)
    assert any(p.endswith(".mat") for p in _files(tmp_path / "matlab_stitch"))
    assert backslashes_written(tmp_path, before) == []


def test_imaris_conversion_with_native_paths(tmp_path):
    """the Imaris conversion (Parallel_Imaris_Writer, whose file finder joined with '\\' on
    Windows before 1.3.0): timepoints.txt, parameters.json and parameters.mat have '/'"""
    from petakit5d.testing import synth
    from petakit5d.tools import imaris

    if not imaris.imaris_available():
        pytest.skip("Parallel_Imaris_Writer is not installed (the imaris extra)")
    data = tmp_path / "d"
    data.mkdir()
    fsn = "Scan_Iter_{t:04d}_0000_CamA_ch0_CAM1_stack0000_488nm_0000000msec_{a:010d}msecAbs"
    for t in range(2):
        v = synth.CounterRNG(5, f"t{t}").integers(1, 500, (8, 16, 16)).astype(np.uint16)
        synth.write_tiff(data / f"{fsn.format(t=t, a=106060251 + t)}.tif", v)
    before = _files(tmp_path)
    given = native(data) + os.sep
    imaris.imaris_conversion_dataset(
        given, channel_patterns=("CamA",), pixel_sizes=(0.2, 0.108, 0.108),
        block_size=(16, 16, 16), parse_cluster=False, master_compute=True, cpus_per_task=2,
    )  # fmt: skip
    ims = data / "imaris"
    assert len(list(ims.glob("*.ims"))) == 1
    lines = (ims / "timepoints.txt").read_text().splitlines()
    assert lines[0] == f"Folder Names: {paths.slash_path(given)}"
    assert backslashes_written(tmp_path, before) == []
