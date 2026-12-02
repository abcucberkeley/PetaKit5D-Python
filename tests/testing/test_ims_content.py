"""The harness's ims kind: Imaris files compared by content (testing.content.ims_content and
compare's file trees), not by their bytes, which differ between two runs of the same
conversion."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from petakit5d.testing import content, synth
from petakit5d.testing.compare import (
    FileItem,
    FileTree,
    Masks,
    compare_trees,
    describe_tree,
    file_kind,
    scan_tree,
    tree,
)
from petakit5d.testing.content import ims_content, ims_digest
from petakit5d.tools import imaris

NO_PIW = (
    "parallel_imaris_writer is not installed (the imaris extra); GitHub CI skips the conversions "
    "until Parallel_Imaris_Writer 1.2.0 is on PyPI"
)
needs_piw = pytest.mark.skipif(not imaris.imaris_available(), reason=NO_PIW)
NAMES = ("s_CamA_ch0_0000000msecAbs_t0", "s_CamB_ch0_0000000msecAbs_t0")


def vol(c, shape=(6, 11, 9)):
    a = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape) * (c + 1) + 100
    return np.ascontiguousarray(a)


def convert(
    folder: Path, out: str, vols=None, pixel_sizes=(0.2, 0.108, 0.108), patterns=("CamA", "CamB")
):
    folder.mkdir(parents=True, exist_ok=True)
    for c, name in enumerate(NAMES):
        synth.write_tiff(folder / f"{name}.tif", vols[c] if vols else vol(c))
    imaris.imaris_conversion_dataset(
        str(folder) + "/",
        channel_patterns=patterns,
        pixel_sizes=pixel_sizes,
        block_size=(8, 8, 8),
        result_dir_name=out,
        parse_cluster=False,
        cpus_per_task=1,
    )
    return folder / out / f"{NAMES[0]}.ims"


def test_ims_is_a_file_kind():
    assert file_kind("d/imaris/x.ims") == "ims"
    assert file_kind("d/imaris/x.IMS") == "ims"


def test_time_points_are_normalised():
    attrs = {
        "/DataSetInfo/Image/RecordingDate": "2026-12-01 06:35:40",
        "/DataSetInfo/TimeInfo/TimePoint1": "2026-12-01 06:35:40.000",
        "/DataSetInfo/TimeInfo/TimePoint2": "2026-12-01 06:35:41.500",
        "/DataSetInfo/ImarisDataSet/Version": "1.2.0",
        "/DataSetInfo/Image/X": "40",
    }
    out = content._ims_normalise(attrs)
    assert out == {
        "/DataSetInfo/Image/RecordingDate": "<start>",
        "/DataSetInfo/TimeInfo/TimePoint1": "<start>+0ms",
        "/DataSetInfo/TimeInfo/TimePoint2": "<start>+1500ms",
        "/DataSetInfo/Image/X": "40",
    }


def test_a_file_that_is_not_hdf5(tmp_path):
    p = tmp_path / "x.ims"
    p.write_bytes(b"an earlier result")
    assert ims_content(p) is None


@needs_piw
def test_two_conversions_of_one_input_are_equal(tmp_path):
    a = convert(tmp_path / "d", "a")
    b = convert(tmp_path / "d", "b")
    assert ims_content(a) == ims_content(b)
    spec = tree(ignore_fields=("resultDirName",), text_format=False)
    rep = compare_trees(scan_tree(tmp_path / "d" / "a"), scan_tree(tmp_path / "d" / "b"), spec)
    assert rep.ok, rep.text()


@needs_piw
def test_differences_are_named(tmp_path):
    ref = convert(tmp_path / "r", "imaris")
    voxel = [vol(0).copy(), vol(1)]
    voxel[0][3, 4, 5] += 1
    cases = {
        "voxel": (convert(tmp_path / "v", "imaris", vols=voxel), "TimePoint 0/Channel 0/Data"),
        "size": (convert(tmp_path / "s", "imaris", pixel_sizes=(0.2, 0.108, 0.1)), "ExtMax1"),
        "name": (convert(tmp_path / "n", "imaris", patterns=("CamA_", "CamB")), "Channel 0/Name"),
    }
    for what, (act, named) in cases.items():
        assert ims_digest(ims_content(act)) != ims_digest(ims_content(ref)), what
        rep = compare_trees(scan_tree(ref.parent), scan_tree(act.parent), tree())
        assert not rep.ok, what
        text = rep.text()
        assert named in text, (what, text)
    # the voxel is reported value by value with the store's files
    rep = compare_trees(scan_tree(ref.parent), scan_tree(cases["voxel"][0].parent), tree())
    assert "1 of" in rep.text() or "differ" in rep.text()


@needs_piw
def test_manifest_descriptor_compares_as_the_file(tmp_path):
    ref = convert(tmp_path / "r", "imaris")
    act = convert(tmp_path / "a", "imaris")
    t = scan_tree(ref.parent)
    d = describe_tree(t, tree(), Masks())
    entry = d["files"][f"{NAMES[0]}.ims"][0]
    assert entry["k"] == "ims" and entry["sha"] == ims_digest(ims_content(ref))
    assert "/DataSetInfo/Channel 1/Name" in entry["attrs"]
    manifest = FileTree(
        {n: [FileItem(e["rel"], e["k"], None, e) for e in es] for n, es in d["files"].items()}
    )
    rep = compare_trees(manifest, scan_tree(act.parent), tree())
    # parameters and timepoints differ only by the folder; the .ims is equal
    assert not any(p.path.endswith(".ims") for p in rep.problems), rep.text()


@needs_piw
def test_the_two_decoders_agree(tmp_path):
    pytest.importorskip("hdf5plugin")
    import h5py

    out = convert(tmp_path / "d", "imaris")
    c = ims_content(out)
    for p, (size, _, sha) in c["dsets"].items():
        if content._IMS_DATA.search(p) is None:
            continue
        level, t, ch = (int(x) for x in content._IMS_DATA.search(p).groups())
        a = content.ims_data_h5py(out, level, t, ch, size)
        assert content._ims_hash(a) == sha
        with h5py.File(out, "r") as f:
            import hdf5plugin  # noqa: F401

            full = f[p][()]
        # the padding outside the true size is zero
        pad = full.copy()
        pad[: size[0], : size[1], : size[2]] = 0
        assert not pad.any()


@needs_piw
def test_undecided_without_a_decoder(tmp_path, monkeypatch):
    out = convert(tmp_path / "d", "imaris")
    shutil.copy(out, tmp_path / "copy.ims")
    monkeypatch.setattr(content, "_ims_decoder", lambda: None)
    c = ims_content(tmp_path / "copy.ims")
    assert c["undecided"] and ims_digest(c) is None
    rep = compare_trees(scan_tree(out.parent), scan_tree(out.parent), tree())
    assert rep.undecided and rep.ok
