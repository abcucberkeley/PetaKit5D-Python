"""What the dataset functions of the tools say about a call (``pipeline.datasets``; parity rows TL1
to TL6): failed tasks, results of other settings, the input's format, files left out, a folder with
one MIP, a full disk, default geometry values."""

from __future__ import annotations

import io
import os
import re
import shutil
import warnings
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest

from petakit5d.io import read_tiff, read_zarr, write_tiff, write_zarr

LOCAL = {"parse_cluster": False, "master_compute": True}
SHAPE = (4, 12, 10)
NAME = "Scan_Iter_0000_{}_CAM1_stack{:04d}_488nm.{}"


def volume(k=0):
    rng = np.random.default_rng(k)
    return rng.integers(1, 4000, SHAPE, dtype=np.uint16)


def files(folder, fmt="tif", channels=("CamA_ch0", "CamB_ch0"), n=1):
    Path(folder).mkdir(parents=True, exist_ok=True)
    out = []
    for c in channels:
        for t in range(n):
            p = f"{folder}/{NAME.format(c, t, fmt)}"
            if fmt == "zarr":
                write_zarr(volume(t), p, block_size=(4, 8, 8))
            else:
                write_tiff(volume(t), p)
            out.append(p)
    return out


def crop(path, **kw):
    from petakit5d.tools import crop_dataset

    return crop_dataset(path, input_bbox=(0, 0, 0, 3, 8, 8), **{**LOCAL, **kw})


def mips(path, **kw):
    from petakit5d.tools import mip_dataset

    return mip_dataset(path, **{**LOCAL, **kw})


def resample(path, **kw):
    from petakit5d.tools import resample_dataset

    return resample_dataset(path, (2, 2, 2), **{**LOCAL, **kw})


def masks(path, **kw):
    from petakit5d.tools.mip_masks import generate_mip_masks

    return generate_mip_masks(path, **{**LOCAL, **kw})


def unmix(path, **kw):
    from petakit5d.tools import unmix_channels_dataset

    return unmix_channels_dataset(path, unmix_factors=(1, -0.1), **{**LOCAL, **kw})


def flat(path, **kw):
    from petakit5d.flatfield.estimation import flatfield_background_dataset

    return flatfield_background_dataset(path, **{**LOCAL, **kw})


RESULTS = {crop: "Cropped", mips: "MIPs", resample: "resampled", unmix: "Unmixed"}


def recorded(func, *args, **kw):
    with warnings.catch_warnings(record=True) as got:
        warnings.simplefilter("always")
        func(*args, **kw)
    return [w for w in got if getattr(w.message, "identifier", "").startswith("petakit5d:")]


def ids(got):
    return [w.message.identifier.split(":", 1)[1] for w in got]


# ---------------------------------------------------------------------------------------------
# the input's format (TL3)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("func", RESULTS, ids=lambda f: f.__name__)
def test_the_format_that_is_there_is_taken(tmp_path, capsys, func):
    files(tmp_path / "t", "tif")
    files(tmp_path / "z", "zarr")
    func(str(tmp_path / "t"))
    assert "zarr files are taken" not in capsys.readouterr().out
    func(str(tmp_path / "z"))
    out = capsys.readouterr().out
    assert len(re.findall("no tiff file matches, the zarr files are taken", out)) == 1
    a = sorted(p.name for p in (tmp_path / "t" / RESULTS[func]).glob("*.tif"))
    b = sorted(p.name for p in (tmp_path / "z" / RESULTS[func]).glob("*.tif"))
    assert a == b != []
    for n in a:
        x, y = (read_tiff(f"{tmp_path}/{d}/{RESULTS[func]}/{n}") for d in "tz")
        assert np.array_equal(x, y)


def test_tiff_wins_where_both_formats_match(tmp_path, capsys):
    files(tmp_path, "tif", ("CamA_ch0",))
    files(tmp_path, "zarr", ("CamA_ch0", "CamB_ch0"))
    crop(str(tmp_path))
    out = capsys.readouterr().out
    assert "tiff and zarr files match the channel patterns: the tiff files are taken" in out
    assert "(zarr_file=True takes the zarr files)" in out
    assert len(list((tmp_path / "Cropped").glob("*.tif"))) == 1
    # an explicit option is quiet and wins
    crop(str(tmp_path), zarr_file=True, result_dir_name="z")
    assert "files are taken" not in capsys.readouterr().out
    assert len(list((tmp_path / "z").glob("*.tif"))) == 2


def test_folders_named_tif_are_not_tiff_files(tmp_path, capsys):
    """the zarr results of large files that an earlier version (and MATLAB) named .tif"""
    for f in files(tmp_path, "zarr"):
        shutil.copytree(f, f"{f[: -len('.zarr')]}.tif")
    mips(str(tmp_path))
    assert "no tiff file matches, the zarr files are taken" in capsys.readouterr().out
    assert len(list((tmp_path / RESULTS[mips]).glob("*.tif"))) == 2
    # alone in their folder they are named in the error
    for f in tmp_path.glob("*.zarr"):
        shutil.rmtree(f)
    with pytest.raises(Exception, match=r"2 \.tif that are folders .* rename them to \.zarr"):
        mips(str(tmp_path), result_dir_name="again")


@pytest.mark.parametrize("func", [*RESULTS, masks, flat], ids=lambda f: f.__name__)
def test_a_call_without_files_is_an_error_that_names_them(tmp_path, func):
    files(tmp_path, "tif", ("Cam9_x",))
    (tmp_path / "CamA_ch0_CamB_ch0.tiff").write_bytes(b"")
    before = sorted(os.listdir(tmp_path))
    with pytest.raises(Exception, match="nothing to do") as e:
        func(str(tmp_path))
    assert e.value.identifier.endswith(":noInputFiles")
    text = str(e.value)
    assert tmp_path.as_posix() in text and "Cam" in text and "\n" not in text
    assert "1 .tif, 0 of them with a pattern" in text
    assert "only names that end with .tif are read" in text
    assert sorted(os.listdir(tmp_path)) == before


@pytest.mark.parametrize("given", [True, False])
def test_the_error_of_an_explicit_format_names_the_other(tmp_path, given):
    files(tmp_path, "tif" if given else "zarr")
    with pytest.raises(Exception, match=f"zarr_file={given} was given") as e:
        mips(str(tmp_path), zarr_file=given)
    assert f"pass {not given}" in str(e.value)


def test_a_folder_without_files_among_others_is_a_warning(tmp_path):
    files(tmp_path / "a")
    (tmp_path / "b").mkdir()
    for func in (crop, mips, resample):
        got = recorded(func, [str(tmp_path / "a"), str(tmp_path / "b")])
        assert [i.split(":")[1] for i in ids(got)] == ["folderWithoutFiles"]
        assert (tmp_path / "b").as_posix() in str(got[0].message)
        assert len(list((tmp_path / "a" / RESULTS[func]).glob("*.tif"))) >= 2


def test_files_that_the_default_patterns_leave_out(tmp_path):
    files(tmp_path, channels=("CamA_ch0", "CamB_ch0", "CamC_ch0"))
    got = recorded(crop, str(tmp_path))
    assert ids(got) == ["datasets:filesLeftOut"]
    assert "1 of 3 files are left out" in str(got[0].message)
    assert "CamC_ch0" in str(got[0].message)
    assert got[0].filename == __file__  # (the caller of the function)
    # patterns of the user's own are a choice
    assert not recorded(crop, str(tmp_path), channel_patterns=["CamA"], result_dir_name="x")


def test_large_files_take_the_zarr_files(tmp_path, capsys):
    files(tmp_path, "tif")
    files(tmp_path, "zarr")
    kw = {"large_file": True, "batch_size": (4, 8, 8), "block_size": (4, 8, 8)}
    for func in (resample, unmix):  # (they can't take tiffs in blocks)
        func(str(tmp_path), **kw)
        assert "the zarr files are taken" in capsys.readouterr().out
    # crop reads large tiffs whole
    crop(str(tmp_path), **kw)
    assert "the tiff files are taken" in capsys.readouterr().out
    a = read_zarr(str(tmp_path / "Cropped" / NAME.format("CamA_ch0", 0, "zarr")))
    assert np.array_equal(a, volume()[:3, :8, :8])


# folders, and the format that each rule takes for the pattern CamA (None: no file): of the whole
# path in its case (the pipeline's listing), of the name alone in any case (the tools')
FOLDERS = {
    "tiff": ("d", ["x_CamA.tif"], [], False, False),
    "zarr": ("d", [], ["x_CamA.zarr"], True, True),
    "both": ("d", ["x_CamA.tif"], ["x_CamA.zarr"], False, False),
    "other_case": ("d", [], ["x_cama.zarr"], None, True),
    "other_case_beside_the_other_format": ("d", ["x_cama.tif"], ["x_CamA.zarr"], True, False),
    "pattern_in_the_folder": ("CamA_d", ["x_ch0.tif"], [], False, None),
    "pattern_in_the_folder_both": ("CamA_d", ["x_ch0.tif"], ["x_CamA.zarr"], False, True),
    "folder_named_tif": ("d", [], ["x_CamA.tif", "x_CamA.zarr"], True, True),
    "only_a_folder_named_tif": ("d", [], ["x_CamA.tif"], None, None),
    "tiff_ending": ("d", ["x_CamA.tiff"], [], None, None),
    "empty": ("d", [], [], None, None),
}


@pytest.mark.parametrize("case", FOLDERS)
def test_both_helpers_take_what_the_listing_takes(tmp_path, case):
    from petakit5d.pipeline import MatlabError, datasets
    from petakit5d.pipeline.filenames import (
        input_is_zarr,
        parse_dataset_filenames,
        parse_image_filenames,
    )

    name, plain, arrays, whole, alone = FOLDERS[case]
    folder = tmp_path / name
    folder.mkdir()
    for n in plain:
        write_tiff(volume(), str(folder / n))
    for n in arrays:
        write_zarr(volume(), str(tmp_path / "a.zarr"), block_size=(4, 8, 8))
        os.rename(tmp_path / "a.zarr", folder / n)
    paths, patterns = [f"{folder}/"], ("CamA",)

    def tool(whole_path):
        return datasets.input_format(
            "f", MatlabError, paths, None, patterns, default_patterns=None, whole_path=whole_path
        )

    listing = {
        True: lambda z: (
            parse_dataset_filenames(
                paths, patterns, False, False, False, [], False, 0, zarr_file=z
            ).fnames
        ),
        False: lambda z: parse_image_filenames(paths, z, patterns).fnames,
    }
    calls = [
        (lambda: input_is_zarr(paths, patterns), whole, True),
        (lambda: tool(True), whole, True),
        (lambda: tool(False), alone, False),
    ]
    texts = []
    for call, wanted, rule in calls:
        if wanted is None:
            with pytest.raises(MatlabError) as e:
                call()
            assert e.value.identifier == "petakit5d:pipeline:noInputFiles"
            texts.append(str(e.value))
            continue
        assert call() is wanted
        got = list(listing[rule](wanted))
        assert got and all(n.endswith(".zarr" if wanted else ".tif") for n in got)
    if case == "only_a_folder_named_tif":
        assert all("1 .tif that is a folder" in t and "to .zarr" in t for t in texts)
    # an explicit format without a file is the same error
    if whole is not None and alone is not None and len(plain) + len(arrays) == 1:
        for call in (
            lambda: input_is_zarr(paths, patterns, not whole),
            lambda: datasets.input_format(
                "f", MatlabError, paths, not whole, patterns, default_patterns=None
            ),
        ):
            with pytest.raises(MatlabError, match=f"zarr_file={not whole} was given") as e:
                call()
            assert e.value.identifier == "petakit5d:pipeline:noInputFiles"


def test_results_named_tif_are_no_results(tmp_path):
    from petakit5d.pipeline.filenames import results_there

    (tmp_path / "a.tif").mkdir()
    assert not results_there([str(tmp_path), str(tmp_path / "none")])
    (tmp_path / "a.zarr").mkdir()
    assert results_there([str(tmp_path)])


def test_zarr_to_tiff_without_a_zarr_file(tmp_path):
    from petakit5d.io.convert import zarr_to_tiff_dataset

    files(tmp_path, "tif")
    with pytest.raises(Exception, match="zarr_to_tiff_dataset: nothing to do") as e:
        zarr_to_tiff_dataset(str(tmp_path), **LOCAL)
    assert e.value.identifier == "petakit5d:pipeline:noInputFiles"


def test_the_resolved_format_is_in_the_parameters_file(tmp_path):
    from petakit5d.io import read_mat

    files(tmp_path, "zarr")
    crop(str(tmp_path))
    pr = read_mat(str(tmp_path / "Cropped" / "parameters.mat"), "pr")["pr"]
    assert bool(np.asarray(pr["zarrFile"]).ravel()[0]) is True


# ---------------------------------------------------------------------------------------------
# the jobs of large files' blocks (TL6)
# ---------------------------------------------------------------------------------------------


def resave(path, **kw):
    from petakit5d.io.resave import resave_zarr_dataset

    kw = {k: v for k, v in kw.items() if k != "large_file"}
    return resave_zarr_dataset(path, channel_patterns=("CamA_ch0",), **{**LOCAL, **kw})


@pytest.mark.parametrize("func", [crop, mips, resample, resave], ids=lambda f: f.__name__)
@pytest.mark.parametrize("cpus", [None, 5])
def test_the_blocks_of_large_files_get_the_calls_job_options(tmp_path, monkeypatch, func, cpus):
    from petakit5d.jobs import framework

    files(tmp_path / "d", "zarr", ("CamA_ch0",))
    calls, run = [], framework.run_tasks

    def spy(inputs, outputs, tasks, **kw):
        calls.append(kw)
        return run(inputs, outputs, tasks, **kw)

    monkeypatch.setattr(framework, "run_tasks", spy)
    logs = f"{tmp_path.as_posix()}/logs/"
    kw = {} if cpus is None else {"cpus_per_task": cpus}
    small = {"batch_size": (4, 8, 8), "block_size": (4, 8, 8)}
    if func is mips:
        del small["block_size"]
    func(str(tmp_path / "d"), large_file=True, job_log_dir=logs, **small, **kw)
    blocks = calls if func is resave else calls[1:]
    assert blocks and all(c["job_log_dir"].rstrip("/") == logs.rstrip("/") for c in calls)
    if func in (crop, mips):
        assert {c.get("cpus_per_task", 1) for c in blocks} == {cpus or 1}


# ---------------------------------------------------------------------------------------------
# results of another call (TL2)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "func, other, name",
    [
        (crop, {"input_bbox": (0, 0, 0, 4, 8, 8)}, "inputBbox"),
        (mips, {"save_16bit": False}, None),
        (resample, {"interp_method": "nearest"}, "interpMethod"),
    ],
    ids=["crop", "mips", "resample"],
)
def test_kept_results_of_other_settings_are_warned_of(tmp_path, func, other, name):
    from petakit5d.tools import crop_dataset

    files(tmp_path)
    if func is crop:
        call = lambda p, **kw: crop_dataset(  # noqa: E731
            p, **{"input_bbox": (0, 0, 0, 3, 8, 8), **LOCAL, **kw}
        )
    else:
        call = func
    path = str(tmp_path)
    assert not recorded(call, path)
    folder = tmp_path / RESULTS[func]
    first = {p.name: p.read_bytes() for p in folder.glob("*.tif")}
    # the same call again, other job options: silent
    assert not recorded(call, path)
    assert not recorded(call, path, cpus_per_task=3)
    got = recorded(call, path, **other)
    assert [i.split(":")[1] for i in ids(got)] == ["resumedWithOtherSettings"]
    text = str(got[0].message)
    assert "\n" not in text and folder.as_posix() in text
    if name:
        assert name in text
    assert {p.name: p.read_bytes() for p in folder.glob("*.tif")} == first
    # another folder: nothing to warn of
    assert not recorded(call, path, result_dir_name="other", **other)


def test_unmixing_says_that_results_are_kept(tmp_path, capsys):
    files(tmp_path)
    unmix(str(tmp_path))
    assert "results exist and are kept" not in capsys.readouterr().out
    unmix(str(tmp_path))
    assert "1 of 1 results exist and are kept" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------------
# failed tasks (TL1)
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def failing(monkeypatch):
    """run_tasks that reports the first task as failed, and runs none"""
    from petakit5d.jobs import framework

    def fake(inputs, outputs, tasks, **kw):
        return [i > 0 for i in range(len(outputs))]

    monkeypatch.setattr(framework, "run_tasks", fake)


@pytest.mark.parametrize("func", [crop, mips, resample, unmix, masks], ids=lambda f: f.__name__)
def test_failed_tasks_are_named_at_the_end(tmp_path, failing, func):
    from petakit5d.pipeline import datasets

    if func is masks:
        for axis in "xyz":
            write_tiff(volume()[0], f"{tmp_path}/CamA_ch0_t0_MIP_{axis}.tif")
            write_tiff(volume()[0], f"{tmp_path}/CamA_ch0_t1_MIP_{axis}.tif")
    else:
        files(tmp_path, n=2)
    n = datasets.failed_calls()
    got = recorded(func, str(tmp_path))
    assert [i.split(":")[1] for i in ids(got)] == ["tasksFailed"]
    text = str(got[0].message)
    assert re.search(r" 1 of \d+ results were not made", text) and "CamA_ch0" in text
    assert "\n" not in text
    assert datasets.failed_calls() == n + 1


def test_the_failed_tasks_of_jobs_name_the_log_folder(tmp_path):
    from petakit5d.pipeline import datasets

    with pytest.warns(datasets.DatasetWarning, match="The logs of their jobs are in ") as got:
        n = datasets.warn_failed(
            "f", ["/x/a.tif", "/x/b.tif"], [f"{tmp_path}/a", f"{tmp_path}/b"],
            [False, True], parse_cluster=True, data_path=str(tmp_path),
            job_log_dir=str(tmp_path / "none"),
        )  # fmt: skip
    assert n == 1
    assert f"{tmp_path.as_posix()}/job_logs" in str(got[0].message)


def test_a_result_that_is_there_did_not_fail(tmp_path):
    from petakit5d.pipeline import datasets

    (tmp_path / "a").write_bytes(b"")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert datasets.warn_failed("f", ["a"], [str(tmp_path / "a")], [False]) == 0
        assert datasets.warn_failed("f", [], [], None) == 0


def test_the_command_line_ends_with_1_after_failed_tasks(tmp_path, failing):
    from petakit5d.cli.main import main

    files(tmp_path, n=2)
    out, err = io.StringIO(), io.StringIO()
    argv = [str(tmp_path), "--parse-cluster", "false"]
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        assert main(["mip_dataset", *argv], stdout=out, stderr=err) == 1


# ---------------------------------------------------------------------------------------------
# the disk, one MIP, the local pool, the defaults (TL4, TL5)
# ---------------------------------------------------------------------------------------------


def test_a_disk_that_is_too_full_is_warned_of(tmp_path, monkeypatch):
    files(tmp_path)
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(10**6, 10**6 - 100, 100))
    got = recorded(crop, str(tmp_path))
    assert ids(got) == ["datasets:diskNearlyFull"]
    # nothing is left to make
    assert not recorded(crop, str(tmp_path))
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(10**6, 0, 10**6))
    assert not recorded(crop, str(tmp_path), result_dir_name="enough")


def test_a_folder_with_one_mip(tmp_path):
    rng = np.random.default_rng(1)
    im = rng.integers(90, 110, (40, 40), dtype=np.uint16)
    im[10:20, 10:20] += 900
    names = []
    for d, n in (("one", 1), ("two", 2)):
        (tmp_path / d).mkdir()
        for t in range(n):
            write_tiff(im, f"{tmp_path}/{d}/CamA_ch0_t{t}_MIP_z.tif")
        masks(str(tmp_path / d), axis=(1, 0, 0))
        names.append(sorted((tmp_path / d).glob("*/*_t0_*.tif")))
    assert len(names[0]) == len(names[1]) == 1
    assert np.array_equal(read_tiff(str(names[0][0])), read_tiff(str(names[1][0])))


def test_the_parfor_pools_follow_the_cpus_and_the_memory(tmp_path, monkeypatch):
    from petakit5d.jobs import framework

    seen = []
    run = framework.run_tasks

    def spy(*args, **kw):
        if kw.get("cluster_type") == "parfor":
            seen.append(kw)
        return run(*args, **kw)

    monkeypatch.setattr(framework, "run_tasks", spy)
    files(tmp_path, "tif")
    files(tmp_path, "zarr")
    mips(str(tmp_path), zarr_file=False, parse_parfor=True)
    kw = {"zarr_file": True, "large_file": True, "batch_size": (4, 8, 8)}
    mips(str(tmp_path), result_dir_name="large", parse_parfor=True, **kw)
    assert seen
    for s in seen:
        assert "local_worker_num" not in s
        assert s["mem_allocate"] > 0


def test_default_geometry_values_are_printed(capsys):
    from petakit5d.pipeline.datasets import print_defaults

    print_defaults("f", dz=(0.1, 0.1, " um"), angle=(32.45, 31.5, " degrees"))
    assert capsys.readouterr().out == "f works with the default dz 0.1 um: give the data's own.\n"
    print_defaults("f", dz=(0.2, 0.1, " um"))
    assert capsys.readouterr().out == ""
