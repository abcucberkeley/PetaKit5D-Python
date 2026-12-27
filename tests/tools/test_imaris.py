"""The Imaris conversion (petakit5d.tools.imaris, task B01).

Oracle cases against MATLAB's XR_imaris_conversion_data_wrapper run with Parallel_Imaris_Writer
1.4.0's command line as its converter (``converterPath``, through a launcher that MATLAB's code
writes): TIFF and MATLAB's zarr series of two channels and time points, a box, MATLAB's
defaults, voxel and block sizes that are not short decimals, each type PIW writes, time stamps
in the names, two resolution levels, the patterns' order, the result folder's options, an
existing result, two datasets, a dataset without files, a dataset in two folders, MATLAB's size
checks and inputParser's refusals. The .ims files are compared by content (testing.content's
ims kind). Reference-only cases record MATLAB as shipped (the bundled 1.1.0 converter), MATLAB's
refusal of a box with TIFF input and a pattern without files.

Then ImarisConversionTest (tests/analysis) in intent, the port's (z, y, x) zarr, the port's own
errors (each before anything is made), the missing extra, laziness, threads, the libgomp of the
process, and the conversion with one task per volume. Tests that convert need
Parallel_Imaris_Writer (the imaris extra); the others use a stand-in that records what PIW is
given.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

from petakit5d.core.arrays import to_matlab
from petakit5d.testing import oracle, slurm_fake, synth
from petakit5d.testing.cases import Case, InPath, Tree
from petakit5d.testing.compare import tree
from petakit5d.testing.synth import CounterRNG
from petakit5d.tools import imaris

NO_PIW = (
    "parallel_imaris_writer is not installed (the imaris extra, which GitHub CI installs); "
    "without it the conversions skip"
)
needs_piw = pytest.mark.skipif(not imaris.imaris_available(), reason=NO_PIW)
fake_slurm = slurm_fake.fake_slurm  # (the fixture)

# ImarisConversionTest's ImSize [40 32 20] (y, x, z) and PixelSizes [y x z]
SHAPE = (20, 40, 32)
PIXEL_SIZES = [0.108, 0.108, 0.2]
FSN = (
    "Scan_Iter_{t:04d}_0000_{cam}_ch0_CAM1_stack0000_488nm_0000000msec_{abs:010d}msecAbs_000x_000y_"
    "000z_0000t"
)
CAMS = ("CamA", "CamB")
LOCAL = ["parseCluster", False, "masterCompute", True, "cpusPerTask", 2]
ERRORS = (imaris.ImarisError, ValueError, TypeError)


# ---------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------


def volume(shape, cls, name, t=0, c=0):
    """a deterministic (z, y, x) volume whose channels and time points have distinct ranges; its
    first voxel holds the maximum (writeTimeSeries' im(1))"""
    rng = CounterRNG(0, f"b01/{name}/{t}/{c}")
    shape = tuple(int(s) for s in shape)
    if cls == "uint8":
        a = (20 + 40 * t + 20 * c + rng.integers(0, 15, shape, dtype=np.uint16)).astype(np.uint8)
        a[0, 0, 0] = 40 + 40 * t + 20 * c
    elif cls == "single":
        a = (rng.normal(shape) * 10.0 + 400 + 1000 * t + 500 * c).astype(np.float32)
        a[0, 0, 0] = np.float32(500 + 1000 * t + 500 * c)
    else:
        dt = np.uint32 if cls == "uint32" else np.uint16
        base = 70000 if cls == "uint32" else 400
        a = (
            base
            + 1000 * t
            + 500 * c
            + rng.integers(1, 101, shape, dtype=np.uint16).astype(np.int64)
        )
        a = a.astype(dt)
        a[0, 0, 0] = base + 200 + 1000 * t + 500 * c
    return np.ascontiguousarray(a)


def write(path, vol, fmt, layout="matlab", chunks=(8, 16, 16)):
    if fmt == "zarr":
        synth.write_zarr(path, vol, block_size=chunks, layout=layout)
    else:
        synth.write_tiff(path, vol)


def series(
    fmt="tif",
    shape=SHAPE,
    cls="uint16",
    nt=2,
    cams=CAMS,
    stamps=None,
    layout="matlab",
    tag="s",
    marks=False,
    extra=None,
):
    """a time series of channels (``cams``), as files of MATLAB's names; ``marks``: the three
    marker voxels of bboxCropsTheBoxOfTheDefinition; ``extra``: more (name, volume) files"""

    def make(folder):
        folder = Path(folder)
        for t in range(nt):
            for c, cam in enumerate(cams):
                a = volume(shape, cls, tag, t, c)
                if marks:
                    a = a.copy()
                    a[3, 1, 2] = 5000  # the box's first voxel, (z, y, x) of MATLAB's [2 3 4]
                    a[2, 0, 1] = 6000  # just before it
                    a[13, 11, 12] = 7000  # just past its end [11 12 13]
                ab = 106060251 + (stamps[t] if stamps else 0)
                name = FSN.format(t=t, cam=cam, abs=ab)
                write(folder / f"{name}.{'zarr' if fmt == 'zarr' else 'tif'}", a, fmt, layout)
        for name, a in extra or ():
            write(folder / name, a, fmt, layout)

    return make


def first_name(cam="CamA", t=0, stamps=None):
    return FSN.format(t=t, cam=cam, abs=106060251 + (stamps[t] if stamps else 0))


# ---------------------------------------------------------------------------------------------
# a stand-in for Parallel_Imaris_Writer that records what it is given
# ---------------------------------------------------------------------------------------------


class FakePIW:
    """records find_input_files and convert_to_ims; the conversion writes a small file"""

    __version__ = "1.5.0"

    def __init__(self):
        self.calls = []

    def find_input_files(self, folders, channel_patterns, reader=None):
        folders = [folders] if isinstance(folders, str) else list(folders)
        exts = (".zarr",) if reader == "zarr" else (".tif", ".tiff")
        out = []
        for p in channel_patterns:
            ch = sorted(
                f"{f}/{n}"
                for f in folders
                for n in os.listdir(f)
                if n.lower().endswith(exts) and p in n and not n.startswith("._")
            )
            if not ch:
                raise FileNotFoundError(
                    f'Given pattern "{p}" was not found in any of the provided folders.'
                )
            out.append(ch)
        if len({len(c) for c in out}) > 1:
            raise ValueError("the channels have different numbers of files")
        return out

    def convert_to_ims(self, file_name, **kw):
        self.calls.append({"file_name": file_name, **kw})
        Path(file_name).write_bytes(b"ims")


@pytest.fixture
def fake_piw(monkeypatch):
    fake = FakePIW()
    monkeypatch.setattr(imaris, "_piw", lambda: fake)
    return fake


@pytest.fixture
def spy(monkeypatch):
    """records run_tasks calls (MATLAB's FrameworkSpyFixture): nothing runs; the outputs are
    made empty, as done tasks leave them"""
    from petakit5d.jobs import framework

    calls = []

    def fake(inputs, outputs, tasks, **kw):
        calls.append({"inputs": list(inputs), "outputs": list(outputs), "tasks": list(tasks), **kw})
        for o in outputs:
            Path(o).touch()
        return [True] * len(tasks)

    monkeypatch.setattr(framework, "run_tasks", fake)
    return calls


def conv_matlab(*args):
    from petakit5d import matlab

    matlab.XR_imaris_conversion_data_wrapper(*args)
    return []


def dataset(tmp_path, make, name="d"):
    folder = tmp_path / name
    folder.mkdir()
    make(folder)
    return str(folder) + "/"


def mp(path) -> str:
    """a path as the wrapper gives it: on Windows with '/' (MATLAB's strrep(dataPath, '\\', '/')
    on PC), elsewhere as it is"""
    return str(path).replace("\\", "/") if os.name == "nt" else str(path)


# ---------------------------------------------------------------------------------------------
# oracle cases: MATLAB's wrapper with PIW 1.4.0's command line (converterPath: a launcher)
# ---------------------------------------------------------------------------------------------

# the release whose command line made the references: MATLAB stops unless the converter on its
# PATH is that release (asked of the Python beside the console script), and the version is in
# the code, so in the cases' keys (1.2.0's, 1.3.0's and 1.3.1's references stay in the store under
# their keys). The extra's floor is newer, 1.5.0, whose files have the content of 1.4.0's in every
# case
PIW_VERSION = "1.4.0"
# MATLAB's system() puts MATLAB's libraries first in LD_LIBRARY_PATH; the console script's Python
# (with NumPy) needs the system's libstdc++, so the converter runs through a launcher without it
# (in /dev/shm: its path goes into parameters.json, and the job's temporary folder has the user's
# name)
LAUNCH = (
    '[s, v] = system(\'unset LD_LIBRARY_PATH; "$(dirname "$(command -v parallelimariswriter)")'
    '/python" -c "import parallel_imaris_writer as p; print(p.__version__)"\'); '
    f"assert(s == 0 && strcmp(strtrim(v), '{PIW_VERSION}'), 'pkpy:piwVersion', "
    f"'the converter is not Parallel_Imaris_Writer {PIW_VERSION}: %s', v); "
    "f = [tempname('/dev/shm'), '.sh']; fid = fopen(f, 'w'); "
    "fprintf(fid, '#!/bin/bash\\nunset LD_LIBRARY_PATH\\nexec parallelimariswriter \"$@\"\\n'); "
    "fclose(fid); fileattrib(f, '+x'); c = onCleanup(@() delete(f)); "
)
CONV_PIW = (
    LAUNCH + "XR_imaris_conversion_data_wrapper(in{1}, in{2 : end}, 'converterPath', f); out = {};"
)
CONV_SHIPPED = "XR_imaris_conversion_data_wrapper(in{:}); out = {};"
TREE = tree(ignore_fields=("converterPath",), text_format=False)
# MATLAB's -F of a dataset in several folders ends with the root folder '/' (its path loop
# appends '/' to the dataset's cell as one more folder): masked on both sides
TREE_FOLDERS = tree(
    ignore_fields=("converterPath",),
    text_format=False,
    masks=[(r"(Folder Names: [^\n]*),/(\n)", r"\1\2")],
)


def conv(cid, make, *args, code=CONV_PIW, error=False, python=conv_matlab, spec=TREE, more=None):
    inputs = {"d": Tree(make, "d")}
    lead = [InPath("d")]
    if more:
        inputs.update({k: Tree(m, k) for k, m in more.items()})
        # one dataset in several folders: a cell inside the cell of datasets
        lead = [[[InPath("d"), *(InPath(k) for k in more)]]] if spec is TREE_FOLDERS else lead
    return Case(
        cid,
        code=code,
        nargout=0,
        args=[*lead, *args, *LOCAL],
        python=python,
        inputs=inputs,
        tree=spec,
        expect_error=error,
        py_error=ERRORS,
        error_message=True,
    )


def two_datasets(cid, make_a, make_b, *args, python=conv_matlab, error=False):
    return Case(
        cid,
        code=CONV_PIW,
        nargout=0,
        args=[[InPath("a"), InPath("b")], *args, *LOCAL],
        python=python,
        inputs={"a": Tree(make_a, "a"), "b": Tree(make_b, "b")},
        tree=TREE,
        expect_error=error,
    )


AB = ["channelPatterns", ["CamA", "CamB"]]
STD = [*AB, "pixelSizes", PIXEL_SIZES, "blockSize", [16, 16, 16]]
DEFAULT_CAMS = ("CamA_ch0", "CamA_ch1", "CamB_ch0")


def default_files(folder):
    # MATLAB's default patterns, one time point (the names hold the patterns)
    for c, cam in enumerate(DEFAULT_CAMS):
        name = (
            f"Scan_Iter_0000_0000_{cam}_CAM1_stack0000_488nm_0000000msec_0106060251msecAbs_000x_"
            "000y_000z_0000t"
        )
        synth.write_tiff(Path(folder) / f"{name}.tif", volume((70, 72, 66), "uint16", "def", 0, c))


def existing_result(folder):
    series("tif", tag="ex")(folder)
    (Path(folder) / "imaris").mkdir()
    (Path(folder) / "imaris" / f"{first_name()}.ims").write_bytes(b"an earlier result")


def other_result_folder(folder):
    series("tif", tag="rd")(folder)
    (Path(folder) / "ims_out").mkdir()
    (Path(folder) / "ims_out" / "old.txt").write_text("old\n", newline="\n")


def odd_size_series(fmt):
    # a third time point of another size, in both channels
    ext = "zarr" if fmt == "zarr" else "tif"
    big = [
        (
            f"{first_name(cam, 2)}.{ext}",
            volume((SHAPE[0] + 4, SHAPE[1], SHAPE[2]), "uint16", "big", 2, c),
        )
        for c, cam in enumerate(CAMS)
    ]
    return series(fmt, tag="mm", extra=big)


STAMPS = [0, 1500, 4250]
LEVELS = (130, 520, 515)  # large enough for two resolution levels, not multiples of 16

CASES = [
    conv("conv.tiff.series", series("tif"), *STD),
    conv("conv.zarr.series", series("zarr"), *STD, "zarrFile", True),
    conv(
        "conv.zarr.bbox",
        series("zarr", nt=1, marks=True, tag="bx"),
        *STD,
        "zarrFile",
        True,
        "inputBbox",
        [2, 3, 4, 11, 12, 13],
    ),
    conv("conv.defaults", default_files),
    conv(
        "conv.values",
        series("tif", shape=(13, 37, 29), nt=3, cams=("CamA",), tag="va"),
        "channelPatterns",
        ["CamA"],
        "pixelSizes",
        [0.108, 0.108, 10.5],
        "blockSize",
        [8, 8, 128],
    ),
    conv(
        "conv.values.not_short",
        series("tif", shape=(9, 21, 17), nt=1, tag="ns"),
        *AB,
        "pixelSizes",
        [0.1 + 0.2, 1 / 3, 0.0001234567890123],
        "blockSize",
        [5, 7, 3],
    ),
    *[
        conv(
            f"conv.types.{cls}.{fmt}",
            series(fmt, shape=(11, 24, 19), cls=cls, tag=f"ty{cls}"),
            *STD,
            "zarrFile",
            fmt == "zarr",
        )
        for cls in ("uint8", "single", "uint32")
        for fmt in ("tif", "zarr")
    ],
    conv("conv.stamps", series("tif", nt=3, stamps=STAMPS, tag="st"), *STD),
    conv(
        "conv.levels",
        series("zarr", shape=LEVELS, nt=1, cams=("CamA",), tag="lv"),
        "channelPatterns",
        ["CamA"],
        "zarrFile",
        True,
        "blockSize",
        [64, 64, 64],
    ),
    conv("conv.pattern_order", series("tif", tag="po"), "channelPatterns", ["CamB", "CamA"]),
    conv(
        "conv.result_dir",
        other_result_folder,
        *STD,
        "resultDirName",
        "ims_out",
        "overwrite",
        True,
        "uuid",
        "u1234",
    ),
    conv("conv.existing", existing_result, *STD),
    two_datasets("conv.two_datasets", series("tif", tag="t1"), series("tif", tag="t2"), *STD),
    # MATLAB warns, then fails in its framework on the dataset without files (an empty input
    # and output); the port skips that dataset (test_two_datasets_and_one_without_files):
    # reference only
    two_datasets(
        "conv.no_files",
        series("tif", cams=("CamC",), tag="nf1"),
        series("tif", tag="nf2"),
        *STD,
        python=None,
        error=True,
    ),
    conv(
        "conv.pattern_without_files",
        series("tif", tag="pw"),
        "channelPatterns",
        ["CamA", "CamB", "CamC"],
        python=None,
    ),
    conv(
        "conv.two_folders",
        series("tif", nt=1, tag="f1"),
        *STD,
        spec=TREE_FOLDERS,
        more={"e": series("tif", nt=1, cams=("CamA", "CamB"), tag="f2", stamps=[2000])},
    ),
    conv("size.mismatch.error.tiff", odd_size_series("tif"), *AB, error=True),
    conv("size.mismatch.error.zarr", odd_size_series("zarr"), *AB, "zarrFile", True, error=True),
    conv(
        "size.bbox_inside",
        odd_size_series("zarr"),
        *AB,
        "zarrFile",
        True,
        "inputBbox",
        [1, 1, 1, 10, 10, 10],
    ),
    conv(
        "size.bbox_past.error",
        odd_size_series("zarr"),
        *AB,
        "zarrFile",
        True,
        "inputBbox",
        [1, 1, 1, 10, 10, SHAPE[0] + 1],
        error=True,
    ),
    # MATLAB refuses a box with TIFF input (the bundled converter cropped it wrong); the port
    # converts it (test_bbox_of_tiff_input_is_cropped)
    conv(
        "bbox.tiff",
        series("tif", nt=1, tag="bt"),
        *AB,
        "inputBbox",
        [1, 1, 1, 10, 10, 10],
        error=True,
        python=None,
    ),
    conv("parse.overwrite.error", series("tif", nt=1, tag="p1"), *AB, "overwrite", 1, error=True),
    conv(
        "parse.patterns.error", series("tif", nt=1, tag="p2"), "channelPatterns", "CamA", error=True
    ),
    # MATLAB as shipped (the bundled 1.1.0 converter): reference only, for the differences
    conv("shipped.tiff.series", series("tif"), *STD, code=CONV_SHIPPED, python=None),
    conv(
        "shipped.zarr.aligned",
        series("zarr", shape=(32, 48, 32), tag="al"),
        *STD,
        "zarrFile",
        True,
        code=CONV_SHIPPED,
        python=None,
    ),
]


@oracle.parametrize(CASES)
def test_matlab(case, tmp_path):
    if not case.expect_error and not imaris.imaris_available():
        pytest.skip(NO_PIW)
    oracle.check(case, tmp_path)


# ---------------------------------------------------------------------------------------------
# ImarisConversionTest in intent
# ---------------------------------------------------------------------------------------------


def convert(path, fmt="tif", **kw):
    args = {
        "channel_patterns": ("CamA", "CamB"),
        "pixel_sizes": (0.2, 0.108, 0.108),
        "zarr_file": fmt == "zarr",
        "block_size": (16, 16, 16),
        "parse_cluster": False,
        "master_compute": True,
        "cpus_per_task": 2,
        **kw,
    }
    imaris.imaris_conversion_dataset(path, **args)
    out = Path(path) / "imaris" / f"{first_name()}.ims"
    assert out.is_file(), "The Imaris file was not written."
    return out


def attr(f, group, name):
    from petakit5d.testing.content import _ims_text

    return _ims_text(f[group].attrs[name])


@needs_piw
def test_converts_channels_and_time_points(tmp_path):
    import h5py

    path = dataset(tmp_path, series("tif", tag="ct"))
    out = convert(path)
    with h5py.File(out, "r") as f:
        for t in range(2):
            for c in range(2):
                g = f"/DataSet/ResolutionLevel 0/TimePoint {t}/Channel {c}"
                assert "Data" in f[g], f"{g} has no Data."
                # the histogram range covers the channel's intensities
                assert float(attr(f, g, "HistogramMax")) == 600 + 1000 * t + 500 * c
        assert int(attr(f, "/DataSetInfo/TimeInfo", "DatasetTimePoints")) == 2
        assert attr(f, "/DataSetInfo/Channel 0", "Name") == "CamA"
    pj = json.loads((Path(path) / "imaris" / "parameters.json").read_text())
    assert pj["pixelSizes"] == [0.108, 0.108, 0.2]
    assert pj["blockSize"] == [16, 16, 16]


@needs_piw
def test_voxel_sizes_are_written(tmp_path):
    import h5py

    out = convert(dataset(tmp_path, series("tif", tag="vs")))
    with h5py.File(out, "r") as f:
        g = "/DataSetInfo/Image"
        dims = [float(attr(f, g, q)) for q in "XYZ"]
        ext = [float(attr(f, g, f"ExtMax{i}")) - float(attr(f, g, f"ExtMin{i}")) for i in range(3)]
    # Imaris X is the image's y, Y its x, Z its z: [0.108 0.108 0.2]
    assert np.allclose(np.divide(ext, dims), PIXEL_SIZES, rtol=1e-6)
    assert dims == [40, 32, 20]


def read_volume(path, t=0, c=0):
    import parallel_imaris_writer as piw

    return piw.read_ims(str(path), 0, t, c, order="C")


@needs_piw
@pytest.mark.parametrize("layout", ["matlab", "native"])
def test_bbox_crops_the_box_of_the_definition(tmp_path, layout):
    # inputBbox is 1-based and inclusive, PIW's box 0-based and end-exclusive: the first voxel of
    # the box holds the crop's maximum; the voxels just before and just past it are larger
    make = series("zarr", nt=1, marks=True, tag="bx", layout=layout)
    a = dataset(tmp_path, make, "a")
    conv_matlab(a, *STD, "zarrFile", True, "inputBbox", [2, 3, 4, 11, 12, 13], *LOCAL)
    b = dataset(tmp_path, make, "b")
    convert(b, "zarr", input_bbox=(3, 1, 2, 13, 11, 12))
    va = read_volume(Path(a) / "imaris" / f"{first_name()}.ims")
    vb = read_volume(Path(b) / "imaris" / f"{first_name()}.ims")
    want = volume(SHAPE, "uint16", "bx", 0, 0).copy()
    want[3, 1, 2] = 5000
    assert va.shape == (10, 10, 10) and va.max() == 5000 and va[0, 0, 0] == 5000
    np.testing.assert_array_equal(va, vb)
    want[2, 0, 1], want[13, 11, 12] = 6000, 7000
    np.testing.assert_array_equal(va, want[3:13, 1:11, 2:12])


@needs_piw
def test_bbox_of_tiff_input_is_cropped(tmp_path):
    # MATLAB refuses it (bboxOfTiffInputIsRefused: the bundled converter cropped tiff wrong);
    # PIW (1.2.0 and later) crops it as zarr input
    from petakit5d.testing.content import ims_content

    t = dataset(tmp_path, series("tif", nt=1, marks=True, tag="bx"), "t")
    z = dataset(tmp_path, series("zarr", nt=1, marks=True, tag="bx"), "z")
    box = (3, 1, 2, 13, 11, 12)
    ft, fz = convert(t, input_bbox=box), convert(z, "zarr", input_bbox=box)
    ct, cz = ims_content(ft), ims_content(fz)
    assert ct["dsets"] == cz["dsets"]
    assert read_volume(ft)[0, 0, 0] == 5000


@needs_piw
@pytest.mark.parametrize("layout", ["matlab", "native"])
def test_zarr_input(tmp_path, layout):
    # both zarr layouts and tiff give the same file; voxel sizes of three values, so that a y/x
    # (or z) swap on either zarr path shows
    import h5py

    from petakit5d.testing.content import ims_content, ims_digest

    sizes = (1.9, 0.7, 0.3)  # (dz, dy, dx)
    z = convert(
        dataset(tmp_path, series("zarr", layout=layout, tag="zi"), "z"), "zarr", pixel_sizes=sizes
    )
    t = convert(dataset(tmp_path, series("tif", tag="zi"), "t"), pixel_sizes=sizes)
    assert ims_digest(ims_content(z)) == ims_digest(ims_content(t))
    np.testing.assert_array_equal(read_volume(z, 1, 1), volume(SHAPE, "uint16", "zi", 1, 1))
    with h5py.File(z, "r") as f:
        g = "/DataSetInfo/Image"
        ext = [float(attr(f, g, f"ExtMax{i}")) - float(attr(f, g, f"ExtMin{i}")) for i in range(3)]
        dims = [float(attr(f, g, q)) for q in "XYZ"]
    # Imaris X is the image's y (ny 40, dy 0.7), Y its x (nx 32, dx 0.3), Z its z (nz 20, 1.9)
    assert dims == [40, 32, 20]
    assert np.allclose(np.divide(ext, dims), [0.7, 0.3, 1.9], rtol=1e-6)


@needs_piw
def test_an_imagej_stack_of_one_directory_is_converted_whole(tmp_path):
    # an ImageJ stack saved as one uncompressed TIFF directory followed by its slices (ImageJ for
    # stacks of 4 GiB or more; tifffile's truncate): the size check counts its slices
    # (getImageSize), and PIW (1.4.0 on) converts them all, where 1.3.1 and earlier converted the
    # first slice only, with no error
    tifffile = pytest.importorskip("tifffile")
    path = tmp_path / "ij"
    path.mkdir()
    vols = [volume(SHAPE, "uint16", "ij", 0, c) for c in range(2)]
    for cam, v in zip(CAMS, vols, strict=True):
        fn = path / f"{first_name(cam)}.tif"
        tifffile.imwrite(fn, v, imagej=True, truncate=True, metadata={"axes": "ZYX"})
        with tifffile.TiffFile(fn) as tf:
            assert len(tf.pages) == 1
    out = convert(str(path) + "/")
    for c, v in enumerate(vols):
        np.testing.assert_array_equal(read_volume(out, 0, c), v)


@needs_piw
def test_a_zarr_chunk_file_that_cannot_be_read_fails_the_conversion(tmp_path):
    # a chunk file cut to half its bytes (a decoding failure on every system): PIW fails the
    # conversion, and the wrapper raises with its message, leaving no Imaris file, no temporary
    # file and no timepoints.txt
    path = dataset(tmp_path, series("zarr", layout="native", tag="cr"))
    arr = Path(path) / f"{first_name('CamB', t=1)}.zarr"
    chunks = sorted(p for p in arr.rglob("*") if p.is_file() and not p.name.startswith("."))
    cut = chunks[len(chunks) // 2]
    cut.write_bytes(cut.read_bytes()[: cut.stat().st_size // 2])
    with pytest.raises(imaris.ImarisError, match=re.escape(arr.name)) as e:
        convert(path, "zarr")
    assert e.value.identifier == "petakit5d:imaris:notConverted"
    assert sorted(p.name for p in (Path(path) / "imaris").iterdir()) == [
        "parameters.json",
        "parameters.mat",
    ]
    assert sorted(p.name for p in Path(path).iterdir() if p.suffix != ".zarr") == ["imaris"]


@needs_piw
def test_native_zarr_equals_matlab_zarr_of_the_oracle_cases(tmp_path):
    # the oracle cases tie MATLAB's zarr (conv.zarr.series, conv.zarr.bbox) to MATLAB's run
    from petakit5d.testing.content import ims_content

    for tag, kw, args in (
        ("s", {}, {}),
        ("bx", {"nt": 1, "marks": True}, {"input_bbox": (3, 1, 2, 13, 11, 12)}),
    ):
        args = {**args, "pixel_sizes": (1.9, 0.7, 0.3)}
        m = convert(dataset(tmp_path, series("zarr", tag=tag, **kw), f"m{tag}"), "zarr", **args)
        n = convert(
            dataset(tmp_path, series("zarr", tag=tag, layout="native", **kw), f"n{tag}"),
            "zarr",
            **args,
        )
        assert ims_content(m) == ims_content(n)


@needs_piw
def test_image_size_is_not_padded_to_blocks(tmp_path):
    # MATLAB's KnownIssue (the bundled converter padded the size to blocks): PIW (1.2.0 on) writes
    # the image's size, and the histogram counts its voxels only
    import h5py

    out = convert(dataset(tmp_path, series("tif", tag="pd")))
    with h5py.File(out, "r") as f:
        g = "/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0"
        sz = [int(attr(f, g, f"ImageSize{q}")) for q in "XYZ"]
        assert sz == [40, 32, 20]
        assert int(np.asarray(f[g + "/Histogram"]).sum()) == 40 * 32 * 20


@needs_piw
def test_creator_and_version_are_pivs(tmp_path):
    import h5py
    import parallel_imaris_writer as piw

    out = convert(dataset(tmp_path, series("tif", nt=1, tag="cv")))
    with h5py.File(out, "r") as f:
        g = "/DataSetInfo/ImarisDataSet"
        assert attr(f, g, "Creator") == "parallelimariswriter"
        assert attr(f, g, "Version") == piw.__version__


@needs_piw
def test_types_convert(tmp_path):
    for cls in ("uint8", "uint32", "single"):
        out = convert(dataset(tmp_path, series("tif", shape=(5, 9, 7), cls=cls, tag=cls), cls))
        v = read_volume(out, 1, 1)
        np.testing.assert_array_equal(v, volume((5, 9, 7), cls, cls, 1, 1))


@needs_piw
def test_zarr_v3_sharded_input(tmp_path):
    # the port's sharded arrays are Zarr v3: converted as its other zarr arrays
    from petakit5d.io import write_zarr
    from petakit5d.testing.content import ims_content

    d = tmp_path / "v3"
    d.mkdir()
    for t in range(2):
        for c, cam in enumerate(CAMS):
            write_zarr(
                volume(SHAPE, "uint16", "v3", t, c),
                str(d / f"{first_name(cam, t)}.zarr"),
                block_size=(8, 16, 16),
                shard_size=(16, 32, 32),
            )
    assert (d / f"{first_name()}.zarr" / "zarr.json").is_file()
    v3 = convert(str(d) + "/", "zarr")
    t = convert(dataset(tmp_path, series("tif", tag="v3"), "t"))
    assert ims_content(v3)["dsets"] == ims_content(t)["dsets"]


@needs_piw
def test_a_second_writer_keeps_the_published_result(tmp_path):
    path = dataset(tmp_path, series("tif", nt=1, tag="sw"))
    out = convert(path)
    before = out.read_bytes()
    # the task of another call finds the result and returns; a task that wrote already keeps it
    imaris.convert_dataset_to_ims(
        [path],
        ["CamA", "CamB"],
        str(out.parent / f"{first_name()}_other.ims"),
        str(out),
        zarr_file=False,
        pixel_sizes=[0.2, 0.108, 0.108],
        block_size=[16, 16, 16],
        input_bbox=None,
        input_axes="yxz",
    )
    assert out.read_bytes() == before
    assert sorted(p.name for p in out.parent.iterdir()) == [
        f"{first_name()}.ims",
        "parameters.json",
        "parameters.mat",
        "timepoints.txt",
    ]


@needs_piw
@pytest.mark.skipif(
    not os.path.exists("/proc/self/maps"), reason="mapped libraries are read from /proc"
)
def test_one_openmp_runtime_after_a_conversion(tmp_path):
    # PIW's wheel must carry the same libgomp as cpp-tiff's and cpp-zarr's, so that the process
    # maps one OpenMP runtime (Linux: PIW 1.4.0 and 1.5.0, cpp-tiff 1.9.0 and 1.9.1 and cpp-zarr
    # 1.9.0 bundle libgomp-6a29c32d.so.1.0.0, one file; PIW 1.3.1 bundled 1.8's
    # libgomp-e985bcbb.so.1.0.0)
    path = dataset(tmp_path, series("tif", nt=1, tag="gomp"))
    code = (
        "import sys, os\n"
        "import cpptiff, cppzarr\n"
        "from petakit5d.tools import imaris_conversion_dataset as f\n"
        "f(sys.argv[1], channel_patterns=('CamA', 'CamB'), parse_cluster=False, cpus_per_task=2)\n"
        "libs = set()\n"
        "for line in open('/proc/self/maps'):\n"
        "    p = line.split(None, 5)\n"
        "    f = p[5].strip() if len(p) == 6 else ''\n"
        "    if os.path.basename(f).startswith(('libgomp', 'libomp', 'libiomp5')):\n"
        "        libs.add(f)\n"
        "print(sorted(libs))\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", code, path], capture_output=True, text=True, check=True
    )
    libs = eval(r.stdout.strip().splitlines()[-1])  # noqa: S307 (our own output)
    assert len(libs) == 1, libs


# ---------------------------------------------------------------------------------------------
# with the stand-in: what PIW is given, names, files, the framework
# ---------------------------------------------------------------------------------------------


def test_piw_gets_the_values_in_zyx(tmp_path, fake_piw):
    # converterArgumentsHaveNoSpaces' intent: the values arrive whole and in the right order
    from petakit5d.core.threads import resolve_threads

    path = dataset(tmp_path, series("tif", tag="na"))
    conv_matlab(path, *AB, "pixelSizes", [0.108, 0.108, 10.5], "blockSize", [8, 8, 128], *LOCAL)
    (c,) = fake_piw.calls
    assert c["voxel_size"] == (10.5, 0.108, 0.108)
    assert c["block_size"] == (128, 8, 8)
    assert c["channel_patterns"] == ["CamA", "CamB"]
    assert c["folders"] == [mp(path)]
    assert (c["order"], c["input_axes"], c["x_on_imaris_x"], c["reader"]) == (
        "C",
        "yxz",
        False,
        "tiff",
    )
    assert c["input_bbox"] is None and c["process_block_size"] is None
    assert c["num_threads"] == resolve_threads()


def test_voxel_sizes_go_through_matlabs_text(tmp_path, fake_piw):
    # MATLAB passes them as '%.20f,' text: a value that is not a short decimal arrives rounded
    from petakit5d.core.text import sprintf, str2double

    path = dataset(tmp_path, series("tif", nt=1, tag="tx"))
    v = 1.2345678901234567e-7
    conv_matlab(path, *AB, "pixelSizes", [v, 0.1 + 0.2, 1 / 3], *LOCAL)
    want = tuple(str2double(sprintf("%.20f", x)) for x in (1 / 3, v, 0.1 + 0.2))
    assert fake_piw.calls[0]["voxel_size"] == want
    assert want[1] != v


def test_zarr_layouts_give_their_axes(tmp_path, fake_piw):
    for layout, axes in (("matlab", "yxz"), ("native", "zyx")):
        path = dataset(tmp_path, series("zarr", layout=layout, nt=1, tag="ax"), layout)
        conv_matlab(path, *AB, "zarrFile", True, "inputBbox", [2, 3, 4, 11, 12, 13], *LOCAL)
        c = fake_piw.calls[-1]
        assert (c["reader"], c["input_axes"]) == ("zarr", axes)
        assert c["input_bbox"] == (3, 1, 2, 13, 11, 12)


def test_names_parameters_and_timepoints(tmp_path, fake_piw):
    path = dataset(tmp_path, series("tif", tag="nm"))
    conv_matlab(path, *STD, "uuid", "u42", *LOCAL)
    ims = Path(path) / "imaris"
    (c,) = fake_piw.calls
    assert c["file_name"] == f"{mp(ims)}/{first_name()}_u42.ims"
    assert (ims / f"{first_name()}.ims").read_bytes() == b"ims"
    pj = json.loads((ims / "parameters.json").read_text())
    assert pj["uuid"] == "u42" and pj["pixelSizes"] == PIXEL_SIZES
    assert pj["channelPatterns"] == ["CamA", "CamB"] and pj["inputBbox"] == []
    lines = (ims / "timepoints.txt").read_text().splitlines()
    p = mp(path)
    assert lines == [
        f"Folder Names: {p}",
        "Channel Pattern: CamA",
        f"{p}/{first_name()}.tif",
        f"{p}/{first_name(t=1)}.tif",
        "Channel Pattern: CamB",
        f"{p}/{first_name('CamB')}.tif",
        f"{p}/{first_name('CamB', 1)}.tif",
    ]
    # an existing result: nothing is converted; the parameters files are written again
    (ims / "parameters.json").unlink()
    conv_matlab(path, *STD, *LOCAL)
    assert len(fake_piw.calls) == 1 and (ims / "parameters.json").is_file()
    assert len((ims / "timepoints.txt").read_text().splitlines()) == 7


def task_args(path, out):
    return {
        "folders": [path],
        "channel_patterns": ["CamA", "CamB"],
        "tmp_fullpath": str(out.parent / f"{first_name()}_u9.ims"),
        "out_fullpath": str(out),
        "zarr_file": False,
        "pixel_sizes": [0.2, 0.108, 0.108],
        "block_size": [16, 16, 16],
        "input_bbox": None,
        "input_axes": "yxz",
    }


def test_a_task_whose_result_exists_does_nothing(tmp_path, fake_piw):
    path = dataset(tmp_path, series("tif", nt=1, tag="te"))
    out = Path(path) / "imaris" / f"{first_name()}.ims"
    out.parent.mkdir()
    out.write_bytes(b"published")
    imaris.convert_dataset_to_ims(**task_args(path, out))
    assert fake_piw.calls == [] and out.read_bytes() == b"published"
    assert sorted(p.name for p in out.parent.iterdir()) == [out.name]


def test_a_second_writer_keeps_the_first_result(tmp_path, fake_piw, monkeypatch):
    # another writer publishes while this task converts: its result is kept, this one removed
    path = dataset(tmp_path, series("tif", nt=1, tag="tw"))
    out = Path(path) / "imaris" / f"{first_name()}.ims"
    out.parent.mkdir()
    convert = fake_piw.convert_to_ims

    def racing(file_name, **kw):
        convert(file_name, **kw)
        out.write_bytes(b"the other writer's")

    monkeypatch.setattr(fake_piw, "convert_to_ims", racing)
    imaris.convert_dataset_to_ims(**task_args(path, out))
    assert out.read_bytes() == b"the other writer's"
    assert sorted(p.name for p in out.parent.iterdir()) == [out.name, "timepoints.txt"]


def test_overwrite_removes_the_result_folder(tmp_path, fake_piw):
    path = dataset(tmp_path, series("tif", nt=1, tag="ow"))
    ims = Path(path) / "imaris"
    ims.mkdir()
    (ims / "old.txt").write_text("old")
    conv_matlab(path, *AB, "overwrite", [True, False], *LOCAL)
    assert not (ims / "old.txt").exists() and (ims / f"{first_name()}.ims").is_file()


def test_master_compute_is_passed_to_the_framework(tmp_path, fake_piw, spy):
    path = dataset(tmp_path, series("tif", tag="mc"))
    for mc in (False, True):
        conv_matlab(path, *AB, "parseCluster", False, "masterCompute", mc, "cpusPerTask", 2)
        c = spy[-1]
        assert c["master_compute"] is mc and c["cpus_per_task"] == 2 and c["parse_cluster"] is False
        assert c["inputs"] == [f"{mp(path)}/{first_name()}.tif"]
        assert c["outputs"] == [f"{mp(path)}imaris/{first_name()}.ims"]


def test_time_points_of_other_times_warn(tmp_path, fake_piw, spy):
    """I11: each channel lacks another time point, so that their numbers of files are equal"""
    path = dataset(tmp_path, series("tif", nt=5))
    kept = [first_name("CamA", 2), first_name("CamB", 3)]
    os.rename(f"{path}{first_name('CamA', 3)}.tif", tmp_path / "a.tif")
    os.rename(f"{path}{first_name('CamB', 2)}.tif", tmp_path / "b.tif")
    with pytest.warns(imaris.ImarisWarning, match="may not belong together: time point 3 is") as w:
        conv_matlab(path, *AB, *LOCAL)
    (one,) = [x for x in w if issubclass(x.category, imaris.ImarisWarning)]
    assert one.message.identifier == "petakit5d:imaris:unlikeFiles"
    assert all(n in str(one.message) for n in kept)
    assert "overwrite=True" in str(one.message)  # (the call's own result is kept without it)
    assert one.filename == __file__
    assert spy[0]["outputs"] == [f"{mp(path)}imaris/{first_name()}.ims"]  # (converted as before)


def test_whole_channels_do_not_warn(tmp_path, fake_piw, spy, recwarn):
    path = dataset(tmp_path, series("tif", nt=3, stamps=(0, 1000, 2000)))
    conv_matlab(path, *AB, *LOCAL)
    assert not [w for w in recwarn if "belong together" in str(w.message)]


def test_two_datasets_and_one_without_files(tmp_path, fake_piw, spy):
    a = dataset(tmp_path, series("tif", cams=("CamC",), tag="a"), "a")
    b = dataset(tmp_path, series("tif", tag="b"), "b")
    with pytest.warns(imaris.ImarisWarning, match="does not contain any file") as w:
        conv_matlab([a, b], *AB, *LOCAL)
    assert w[0].message.identifier == ""
    # (the warning names the caller's line, through the MATLAB-name layer too)
    assert w[0].filename == __file__
    assert spy[0]["outputs"] == [f"{mp(b)}imaris/{first_name()}.ims"]
    assert not (Path(a) / "imaris").exists()


def test_a_dataset_in_two_folders(tmp_path, fake_piw):
    a = dataset(tmp_path, series("tif", nt=1, tag="a"), "a")
    b = dataset(tmp_path, series("tif", nt=1, stamps=[2000], tag="b"), "b")
    conv_matlab([[a, b]], *AB, *LOCAL)
    assert fake_piw.calls[0]["folders"] == [mp(a), mp(b)]
    assert (Path(a) / "imaris" / f"{first_name()}.ims").is_file()
    assert not (Path(b) / "imaris").exists()
    lines = (Path(a) / "imaris" / "timepoints.txt").read_text().splitlines()
    assert lines[0] == f"Folder Names: {mp(a)},{mp(b)}"
    assert lines[2:4] == [
        f"{mp(a)}/{first_name()}.tif",
        f"{mp(b)}/{first_name(stamps=[2000])}.tif",
    ]


def test_files_of_different_sizes_are_rejected(tmp_path, fake_piw, spy):
    path = dataset(tmp_path, odd_size_series("zarr"))
    with pytest.raises(imaris.ImarisError) as e:
        conv_matlab(path, *AB, "zarrFile", True, *LOCAL)
    assert e.value.identifier == "XR_imaris_conversion_data_wrapper:sizeMismatch"
    assert f"{mp(path)}{first_name(t=2)}.zarr: [40 32 24]" in str(e.value)
    assert spy == [] and not (Path(path) / "imaris").exists()
    # a box inside all of them
    conv_matlab(path, *AB, "zarrFile", True, "inputBbox", [1, 1, 1, 10, 10, 10], *LOCAL)
    assert len(spy) == 1
    # a box past the smaller files (and an open end)
    for end in (SHAPE[0] + 1, np.inf):
        with pytest.raises(imaris.ImarisError, match="does not contain inputBbox") as e:
            conv_matlab(path, *AB, "zarrFile", True, "inputBbox", [1, 1, 1, 10, 10, end], *LOCAL)
        assert e.value.identifier == "XR_imaris_conversion_data_wrapper:sizeMismatch"


def port_error(tmp_path, name, make, *args, fmt="tif", **kw):
    n = len(list(tmp_path.glob(f"{name}*")))
    path = dataset(tmp_path, make, f"{name}{n}")
    with pytest.raises(imaris.ImarisError) as e:
        if kw:
            imaris.imaris_conversion_dataset(
                path,
                channel_patterns=("CamA", "CamB"),
                zarr_file=fmt == "zarr",
                parse_cluster=False,
                **kw,
            )
        else:
            conv_matlab(path, *AB, "zarrFile", fmt == "zarr", *args, *LOCAL)
    assert e.value.identifier == f"petakit5d:imaris:{name}", e.value
    assert not (Path(path) / "imaris").exists(), "A result folder was made."
    return str(e.value)


def test_the_ports_errors_come_before_any_output(tmp_path, fake_piw, spy):
    s = series("tif", nt=1, shape=(4, 6, 5), tag="er")
    port_error(tmp_path, "converterPath", s, "converterPath", "/opt/converter")
    i16 = [(f"{first_name(c)}.tif", np.zeros((4, 6, 5), np.int16)) for c in CAMS]
    msg = port_error(tmp_path, "unsupportedType", series("tif", nt=0, extra=i16))
    assert "int16" in msg and "uint16 or single" in msg
    mixed = [
        (f"{first_name()}.tif", np.zeros((4, 6, 5), np.uint8)),
        (f"{first_name('CamB')}.tif", np.zeros((4, 6, 5), np.uint16)),
    ]
    port_error(tmp_path, "typeMismatch", series("tif", nt=0, extra=mixed))

    def layouts(folder):
        synth.write_zarr(
            Path(folder) / f"{first_name()}.zarr", np.zeros((4, 6, 5), np.uint16), layout="matlab"
        )
        synth.write_zarr(
            Path(folder) / f"{first_name('CamB')}.zarr",
            np.zeros((4, 6, 5), np.uint16),
            layout="native",
        )

    port_error(tmp_path, "mixedLayouts", layouts, fmt="zarr")
    # a start of 0 (MATLAB's form), an end before its start, an open end with one file
    port_error(tmp_path, "badBbox", s, "inputBbox", [0, 1, 1, 3, 3, 3])
    port_error(tmp_path, "badBbox", s, "inputBbox", [3, 1, 1, 2, 3, 3])
    one = series("tif", nt=1, cams=("CamA",), shape=(4, 6, 5), tag="one")
    port_error(tmp_path, "badBbox", one, "inputBbox", [1, 1, 1, 7, 3, 3])
    port_error(tmp_path, "badValue", s, "pixelSizes", [0.1, -0.1, 0.2])
    # (0 as MATLAB's text, and infinite as the file's 32-bit float: PIW refuses both)
    port_error(tmp_path, "badValue", s, "pixelSizes", [0.1, 1e-50, 0.2])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # (no cast to 32 bits that overflows)
        port_error(tmp_path, "badValue", s, "pixelSizes", [0.1, 0.1, 1e39])
    port_error(tmp_path, "badValue", s, "blockSize", [8, 0, 8])
    port_error(tmp_path, "badValue", s, process_block_size=(2, 2.5, 2))
    unequal = series(
        "tif",
        nt=1,
        tag="uq",
        shape=(4, 6, 5),
        extra=[(f"{first_name(t=1)}.tif", np.zeros((4, 6, 5), np.uint16))],
    )
    msg = port_error(tmp_path, "inputFiles", unequal)
    assert "different numbers of files" in msg
    assert spy == [] and fake_piw.calls == []


def test_a_pattern_without_files_is_refused(tmp_path, fake_piw):
    # MATLAB makes the folder and the parameters files, then the converter fails and MATLAB
    # returns normally (conv.pattern_without_files); the port refuses it before
    path = dataset(tmp_path, series("tif", nt=1, tag="pw"), "inputFiles")
    with pytest.raises(imaris.ImarisError, match='pattern "CamC"') as e:
        conv_matlab(path, "channelPatterns", ["CamA", "CamB", "CamC"], *LOCAL)
    assert e.value.identifier == "petakit5d:imaris:inputFiles"
    assert not (Path(path) / "imaris").exists()


@needs_piw
@pytest.mark.skipif(os.name == "nt", reason="makes a symbolic link")
def test_a_folder_given_twice_is_refused(tmp_path):
    # (through a link PIW took every image twice until 1.4.0)
    path = dataset(tmp_path, series("tif", nt=1, tag="ft"))
    (tmp_path / "link").symlink_to(path)
    for other in (path, f"{tmp_path}/link/"):
        with pytest.raises(imaris.ImarisError, match="twice") as e:
            convert([[path, other]])
        assert e.value.identifier == "petakit5d:imaris:inputFiles"
    assert not (Path(path) / "imaris").exists()


@pytest.mark.parametrize("fmt", ["tif", "zarr"])
def test_side_files_of_macos_are_no_inputs(tmp_path, fake_piw, spy, fmt):
    # macOS writes '._<name>' beside a file on a network share; it sorts before every name
    path = dataset(tmp_path, series(fmt, tag="sf"))
    (Path(path) / f"._{first_name()}.{fmt}").write_bytes(b"\0\5\26\7side file")
    conv_matlab(path, *AB, "zarrFile", fmt == "zarr", *LOCAL)
    assert spy[0]["inputs"] == [f"{mp(path)}/{first_name()}.{fmt}"]
    assert spy[0]["outputs"] == [f"{mp(path)}imaris/{first_name()}.ims"]
    # a folder with nothing else has no files
    only = tmp_path / "only"
    only.mkdir()
    (only / f"._{first_name()}.{fmt}").write_bytes(b"side file")
    with pytest.warns(imaris.ImarisWarning, match="does not contain any file"):
        conv_matlab(str(only) + "/", *AB, "zarrFile", fmt == "zarr", *LOCAL)
    assert len(spy) == 1


@needs_piw
@pytest.mark.parametrize("fmt", ["tif", "zarr"])
def test_a_dataset_with_side_files_of_macos_converts(tmp_path, fmt):
    path = dataset(tmp_path, series(fmt, tag="sg"))
    (Path(path) / f"._{first_name('CamB')}.{fmt}").write_bytes(b"side file")
    out = convert(path, fmt)
    for t in range(2):
        for c in range(2):
            want = volume(SHAPE, "uint16", "sg", t, c)
            np.testing.assert_array_equal(read_volume(out, t, c), want)


@pytest.mark.parametrize("there", [False, True])
def test_two_datasets_with_one_result_are_refused(tmp_path, fake_piw, spy, there):
    # both would be <parent>/ims/<name>.ims: the second would pass for converted
    a, b = [dataset(tmp_path, series("tif", nt=1, tag=q), q) for q in "ab"]
    if there:
        (tmp_path / "ims").mkdir()
        (tmp_path / "ims" / f"{first_name()}.ims").write_bytes(b"an earlier result")
    with pytest.raises(imaris.ImarisError) as e:
        conv_matlab([a, b], *AB, "resultDirName", "../ims", *LOCAL)
    assert e.value.identifier == "petakit5d:imaris:sameResult"
    assert mp(a) in str(e.value) and mp(b) in str(e.value)
    result = os.path.realpath(tmp_path / "ims" / f"{first_name()}.ims")
    assert f"written to {mp(result)}. " in str(e.value)
    assert spy == [] and (tmp_path / "ims").exists() is there
    # one folder of results is fine as long as the names differ
    for f in Path(b).glob("*.tif"):
        f.rename(f.with_name("b_" + f.name))
    conv_matlab([a, b], *AB, "resultDirName", "../ims", *LOCAL)
    assert len(spy[0]["outputs"]) == 2


@pytest.mark.parametrize(
    "folding",
    [
        pytest.param("system", marks=pytest.mark.skipif(os.name != "nt", reason="Windows' names")),
        "replaced",
    ],
)
def test_two_results_that_differ_in_case_only_are_one_file_on_windows(
    tmp_path, fake_piw, spy, monkeypatch, folding
):
    a, b = [dataset(tmp_path, series("tif", nt=1, tag="case"), q) for q in "ab"]
    for path, start in ((a, "Cell_"), (b, "cell_")):
        for f in Path(path).glob("*.tif"):
            f.rename(f.with_name(start + f.name))
    args = (*AB, "resultDirName", "../ims", *LOCAL)
    if sys.platform == "linux":  # (two files)
        conv_matlab([a, b], *args)
        assert len(spy.pop()["outputs"]) == 2
        shutil.rmtree(tmp_path / "ims")
    if folding == "replaced":  # (Linux's and macOS's normcase changes nothing)
        monkeypatch.setattr(os.path, "normcase", lambda p: os.fspath(p).lower())
    with pytest.raises(imaris.ImarisError) as e:
        conv_matlab([a, b], *args)
    assert e.value.identifier == "petakit5d:imaris:sameResult"
    assert "/ims/cell_" in str(e.value)  # (the name as it is)
    assert spy == [] and not (tmp_path / "ims").exists()
    if folding == "system":  # (one folder in two cases is one dataset)
        conv_matlab([a, a.upper()], *args)
        assert len(spy[0]["outputs"]) == 1


@needs_piw
@pytest.mark.parametrize(
    "by_volume",
    [False, pytest.param(True, marks=pytest.mark.skipif(os.name == "nt", reason="not on Windows"))],
)
def test_a_dataset_given_twice_is_converted_once(tmp_path, by_volume):
    # (two plans in one working folder: PIW's second finish raises since 1.5.0)
    path = dataset(tmp_path, series("tif", tag="dd"))
    given = [path, path, path[:-1]]
    imaris.imaris_conversion_dataset(
        given,
        channel_patterns=CAMS,
        block_size=(16, 16, 16),
        parse_cluster=False,
        cpus_per_task=2,
        task_per_volume=by_volume,
    )
    ims = Path(path) / "imaris"
    out = ims / f"{first_name()}.ims"
    assert sorted(p.name for p in ims.iterdir()) == [out.name, *LEFT, "timepoints.txt"]
    assert (ims / "timepoints.txt").read_text().count("Folder Names") == 1
    np.testing.assert_array_equal(read_volume(out, 1, 1), volume(SHAPE, "uint16", "dd", 1, 1))


@needs_piw
@pytest.mark.parametrize("what", ["infinity", "mask", "large"])
def test_single_data_with_unusual_values_convert(tmp_path, what):
    # (PIW 1.4.0 and earlier never ended with them)
    a = np.ones((20, 100, 90), np.float32)
    if what == "infinity":
        a[3, 4, 5] = np.inf
    elif what == "mask":
        a.ravel()[::4001] = np.nextafter(np.float32(1), np.float32(0))
    else:
        a = np.float32(1e30) * CounterRNG(0, "b01/large").normal(a.shape).astype(np.float32)
    path = dataset(tmp_path, lambda f: write(Path(f) / f"{first_name()}.tif", a, "tif"))
    out = convert(path, channel_patterns=("CamA",))
    np.testing.assert_array_equal(read_volume(out), a)


def test_a_failed_conversion_raises_once_and_leaves_no_markers(tmp_path, fake_piw, monkeypatch):
    # local mode: the conversion runs once, the wrapper raises with PIW's message, and neither
    # the framework's marker, timepoints.txt nor the task's error file is left
    def broken(file_name, **kw):
        fake_piw.calls.append({"file_name": file_name, **kw})
        raise RuntimeError("a truncated chunk")

    monkeypatch.setattr(fake_piw, "convert_to_ims", broken)
    path = dataset(tmp_path, series("tif", nt=1, tag="fc"))
    with pytest.raises(imaris.ImarisError, match="a truncated chunk") as e:
        conv_matlab(path, *AB, *LOCAL)
    assert e.value.identifier == "petakit5d:imaris:notConverted"
    assert len(fake_piw.calls) == 1
    assert sorted(p.name for p in (Path(path) / "imaris").iterdir()) == [
        "parameters.json",
        "parameters.mat",
    ]


@pytest.fixture
def cluster_here(fake_slurm, monkeypatch):
    """a fake Slurm on PATH, this process not counted as a Slurm job (the master's memory check),
    and the cluster loop's clock virtual (its pauses take no time)"""
    from petakit5d.jobs import cluster
    from petakit5d.testing.slurm_fake import SLURM_JOB_VARIABLES

    for name in SLURM_JOB_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    now = [1000.0]

    def sleep(seconds):
        now[0] += seconds + 0.01

    monkeypatch.setattr(cluster, "_clock", lambda: now[0])
    monkeypatch.setattr(cluster, "_sleep", sleep)
    return fake_slurm


def failing(fake):
    def broken(file_name, **kw):
        fake.calls.append({"file_name": file_name, **kw})
        raise RuntimeError("a truncated chunk")

    return broken


@pytest.mark.skipif(os.name == "nt", reason="The fake Slurm needs a POSIX shell.")
def test_one_dataset_on_a_cluster_converts_once_in_this_process(
    tmp_path, fake_piw, monkeypatch, cluster_here
):
    # the defaults on a cluster (parseCluster, masterCompute): one dataset runs in this process,
    # once, and a failure raises without a job
    monkeypatch.setattr(fake_piw, "convert_to_ims", failing(fake_piw))
    path = dataset(tmp_path, series("tif", nt=1, tag="oc"))
    logs = tmp_path / "logs"
    logs.mkdir()
    with pytest.raises(imaris.ImarisError, match="a truncated chunk") as e:
        conv_matlab(path, *AB, "jobLogDir", str(logs), "taskPerVolume", False)
    assert e.value.identifier == "petakit5d:imaris:notConverted"
    assert len(fake_piw.calls) == 1 and cluster_here.call_count("sbatch") == 0
    assert sorted(p.name for p in (Path(path) / "imaris").iterdir()) == [
        "parameters.json",
        "parameters.mat",
    ]


@pytest.mark.skipif(os.name == "nt", reason="The fake Slurm needs a POSIX shell.")
def test_one_dataset_in_a_job_of_the_framework_converts_once_there(
    tmp_path, fake_piw, monkeypatch, cluster_here
):
    # a job of the framework computes its tasks itself, also with masterCompute off: once too
    from petakit5d.jobs.tasks import job_process

    monkeypatch.setattr(fake_piw, "convert_to_ims", failing(fake_piw))
    path = dataset(tmp_path, series("tif", nt=1, tag="oj"))
    logs = tmp_path / "logs"
    logs.mkdir()
    with job_process(), pytest.raises(imaris.ImarisError, match="a truncated chunk"):
        conv_matlab(
            path, *AB, "masterCompute", False, "jobLogDir", str(logs), "taskPerVolume", False
        )
    assert len(fake_piw.calls) == 1 and cluster_here.call_count("sbatch") == 0


@pytest.mark.skipif(os.name == "nt", reason="The fake Slurm needs a POSIX shell.")
def test_jobs_that_leave_no_file_make_the_wrapper_raise(tmp_path, fake_piw, cluster_here):
    # cluster mode through the framework's own loop: the fake Slurm's jobs run nothing, so the
    # two datasets' files are missing after the jobs' tries; the call raises, and leaves no
    # marker
    a = dataset(tmp_path, series("tif", nt=1, tag="ja"), "a")
    b = dataset(tmp_path, series("tif", nt=1, tag="jb"), "b")
    logs = tmp_path / "logs"
    logs.mkdir()
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"maxTrialNum": 1}))
    with pytest.raises(imaris.ImarisError, match="2 of 2 Imaris files were not written") as e:
        conv_matlab(
            [a, b],
            *AB,
            "masterCompute",
            False,
            "jobLogDir",
            str(logs),
            "configFile",
            str(config),
            "taskPerVolume",
            False,
        )
    assert e.value.identifier == "petakit5d:imaris:notConverted"
    assert cluster_here.call_count("sbatch") >= 1 and fake_piw.calls == []
    for d in (a, b):
        assert sorted(p.name for p in (Path(d) / "imaris").iterdir()) == [
            "parameters.json",
            "parameters.mat",
        ]


def test_a_done_flag_without_its_file_raises(tmp_path, fake_piw, monkeypatch):
    # the framework counts a task whose input vanished as done; the .ims must exist too
    from petakit5d.jobs import framework

    monkeypatch.setattr(framework, "run_tasks", lambda i, o, t, **kw: [True] * len(t))
    path = dataset(tmp_path, series("tif", nt=1, tag="dn"))
    with pytest.raises(imaris.ImarisError, match="1 of 1 Imaris files were not written") as e:
        conv_matlab(path, *AB, *LOCAL)
    assert e.value.identifier == "petakit5d:imaris:notConverted"


def test_every_dataset_is_checked_before_anything_is_made(tmp_path, fake_piw, spy):
    good = dataset(tmp_path, series("tif", nt=1, shape=(4, 6, 5), tag="gd"), "good")
    i16 = [(f"{first_name(c)}.tif", np.zeros((4, 6, 5), np.int16)) for c in CAMS]
    bad = dataset(tmp_path, series("tif", nt=0, extra=i16), "bad")
    with pytest.raises(imaris.ImarisError) as e:
        conv_matlab([good, bad], *AB, *LOCAL)
    assert e.value.identifier == "petakit5d:imaris:unsupportedType"
    assert not (Path(good) / "imaris").exists() and not (Path(bad) / "imaris").exists()
    assert spy == []


def matlab_v3(folder: Path, shards, tag: str, nt: int = 1, shape=(8, 20, 16)) -> None:
    """MATLAB's (y, x, z) data as cpp-zarr writes it in order F as Zarr v3 (MATLAB's mex with
    'zarr_format', 3, or convertZarrToV3): a transpose codec reversing the axes, at the top of
    the codecs or inside the sharding codec"""
    import cppzarr

    folder.mkdir()
    for t in range(nt):
        for c, cam in enumerate(CAMS):
            a = to_matlab(volume(shape, "uint16", tag, t, c))
            cppzarr.write_zarr(
                str(folder / f"{first_name(cam, t)}.zarr"),
                np.asfortranarray(a),
                chunks=[8, 8, 8],
                order="F",
                zarr_format=3,
                shards=shards,
            )
    meta = json.loads((folder / f"{first_name()}.zarr" / "zarr.json").read_text())
    codecs = meta["codecs"][0]["configuration"]["codecs"] if shards else meta["codecs"]
    assert codecs[0] == {"configuration": {"order": [2, 1, 0]}, "name": "transpose"}


# what PIW is given, apart from the paths
PIW_KEYS = ("reader", "voxel_size", "block_size", "input_bbox", "order", "input_axes")


@pytest.mark.parametrize("shards", [None, [16, 16, 16]], ids=["v3", "v3Sharded"])
def test_matlabs_zarr_v3_arrays_are_converted_as_its_v2_arrays(tmp_path, fake_piw, shards):
    # MATLAB's layout in Zarr v3 (io's rule: the reversing transpose, at the top or inside the
    # shards): PIW gets what it gets for MATLAB's v2 array of the same data, with a box too (whose
    # check reads the sizes right)
    import shutil

    d3 = tmp_path / "v3"
    matlab_v3(d3, shards, "v3m")
    d2 = dataset(tmp_path, series("zarr", shape=(8, 20, 16), nt=1, tag="v3m"), "v2")
    for box in ([], [1, 1, 1, 10, 10, 6]):
        got = []
        for d in (str(d3) + "/", d2):
            conv_matlab(d, *AB, "zarrFile", True, "inputBbox", box, *LOCAL)
            (c,) = fake_piw.calls
            got.append({k: c[k] for k in PIW_KEYS})
            fake_piw.calls.clear()
            shutil.rmtree(Path(d) / "imaris")
        assert got[0] == got[1] and got[0]["input_axes"] == "yxz", box
    # a box past MATLAB's array: MATLAB's size check, with its sizes
    with pytest.raises(imaris.ImarisError) as e:
        conv_matlab(str(d3) + "/", *AB, "zarrFile", True, "inputBbox", [1, 1, 1, 10, 10, 9], *LOCAL)
    assert e.value.identifier == "XR_imaris_conversion_data_wrapper:sizeMismatch"


@needs_piw
@pytest.mark.parametrize("shards", [None, [16, 16, 16]], ids=["v3", "v3Sharded"])
def test_matlabs_zarr_v3_arrays_convert_as_its_v2_arrays(tmp_path, shards):
    from petakit5d.testing.content import ims_content

    d3 = tmp_path / "v3"
    matlab_v3(d3, shards, "v3r", nt=2, shape=SHAPE)
    d2 = dataset(tmp_path, series("zarr", tag="v3r"), "v2")
    for box in (None, (1, 2, 3, 15, 30, 25)):
        kw = {"pixel_sizes": (1.9, 0.7, 0.3), "input_bbox": box, "overwrite": True}
        z3 = ims_content(convert(str(d3) + "/", "zarr", **kw))
        z2 = ims_content(convert(d2, "zarr", **kw))
        assert z3["dsets"] == z2["dsets"] and z3["attrs"] == z2["attrs"], box


def transposed_v3(folder: Path, sharded: bool, tag: str, order=(0, 1, 2)) -> None:
    """the port's (z, y, x) Zarr v3 arrays with a transpose codec of ``order`` written into
    their zarr.json (the port's writer writes none): at the top, or inside the sharding codec"""
    import cppzarr

    folder.mkdir()
    for t in range(2):
        for c, cam in enumerate(CAMS):
            p = folder / f"{first_name(cam, t)}.zarr"
            cppzarr.write_zarr(
                str(p),
                volume(SHAPE, "uint16", tag, t, c),
                chunks=[8, 16, 16],
                order="C",
                zarr_format=3,
                shards=[16, 32, 32] if sharded else None,
            )
            meta = json.loads((p / "zarr.json").read_text())
            transpose = {
                "name": "transpose",
                "configuration": {"order": order if isinstance(order, str) else list(order)},
            }
            codecs = meta["codecs"]
            if sharded:
                (shard,) = [x for x in codecs if x["name"] == "sharding_indexed"]
                codecs = shard["configuration"]["codecs"]
            codecs.insert(0, transpose)
            (p / "zarr.json").write_text(json.dumps(meta))


@pytest.mark.parametrize("order", [(0, 1, 2), "C"], ids=["identity", "C"])
@pytest.mark.parametrize("sharded", [False, True])
def test_an_identity_transpose_is_not_refused(tmp_path, fake_piw, sharded, order):
    d = tmp_path / "v3i"
    transposed_v3(d, sharded, "v3i", order)
    conv_matlab(str(d) + "/", *AB, "zarrFile", True, *LOCAL)
    (c,) = fake_piw.calls
    assert (c["reader"], c["input_axes"]) == ("zarr", "zyx")


@needs_piw
@pytest.mark.parametrize("sharded", [False, True])
def test_an_identity_transpose_converts_as_tiff(tmp_path, sharded):
    from petakit5d.testing.content import ims_content

    d = tmp_path / "v3i"
    transposed_v3(d, sharded, "v3c")
    z = convert(str(d) + "/", "zarr", pixel_sizes=(1.9, 0.7, 0.3))
    t = convert(dataset(tmp_path, series("tif", tag="v3c"), "t"), pixel_sizes=(1.9, 0.7, 0.3))
    assert ims_content(z)["dsets"] == ims_content(t)["dsets"]
    assert ims_content(z)["attrs"] == ims_content(t)["attrs"]


@pytest.mark.parametrize("sharded", [False, True])
def test_other_v3_axis_orders_are_refused(tmp_path, fake_piw, spy, sharded):
    # io refuses a Zarr v3 array of another axis order (row A2): the wrapper's error, before any
    # output and before MATLAB's size check
    d = tmp_path / "v3o"
    transposed_v3(d, sharded, "v3o", (1, 0, 2))
    for box in ([], [1, 1, 1, 10, 10, 6]):
        with pytest.raises(imaris.ImarisError, match="transpose codec") as e:
            conv_matlab(str(d) + "/", *AB, "zarrFile", True, "inputBbox", box, *LOCAL)
        assert e.value.identifier == "petakit5d:imaris:unsupportedLayout"
        assert isinstance(e.value.__cause__, ValueError)
        assert f"{first_name()}.zarr: " in str(e.value)  # (the file named, before the size check)
    assert not (d / "imaris").exists() and spy == [] and fake_piw.calls == []


def test_a_layout_refused_in_the_size_check_is_the_wrappers_error(
    tmp_path, fake_piw, spy, monkeypatch
):
    # (the size check and the type check read the layout too: the same error if a file changed
    # after the layout check)
    d = tmp_path / "v3o"
    transposed_v3(d, False, "v3s", (0, 2, 1))
    monkeypatch.setattr(imaris, "_check_layouts", lambda files: None)
    with pytest.raises(imaris.ImarisError) as e:
        conv_matlab(str(d) + "/", *AB, "zarrFile", True, *LOCAL)
    assert e.value.identifier == "petakit5d:imaris:unsupportedLayout"
    assert not (d / "imaris").exists() and spy == []


def test_matlab_errors_need_no_extra(tmp_path, monkeypatch, spy):
    # MATLAB's checks come before PIW is imported
    monkeypatch.setitem(sys.modules, "parallel_imaris_writer", None)
    path = dataset(tmp_path, odd_size_series("tif"))
    with pytest.raises(imaris.ImarisError) as e:
        conv_matlab(path, *AB, *LOCAL)
    assert e.value.identifier == "XR_imaris_conversion_data_wrapper:sizeMismatch"


def test_the_missing_extra_says_how_to_install_it(tmp_path, monkeypatch, spy):
    monkeypatch.setitem(sys.modules, "parallel_imaris_writer", None)
    assert not imaris.imaris_available()
    path = dataset(tmp_path, series("tif", nt=1, shape=(4, 6, 5), tag="mx"))
    with pytest.raises(ImportError, match=r'pip install "petakit5d\[imaris\]"'):
        conv_matlab(path, *AB, *LOCAL)
    assert not (Path(path) / "imaris").exists() and spy == []


def test_an_older_piw_is_refused(monkeypatch):
    import types

    old = types.ModuleType("parallel_imaris_writer")
    monkeypatch.setitem(sys.modules, "parallel_imaris_writer", old)
    for found in ("1.1.0", "1.2.0", "1.3.0", "1.3.1", "1.4.0"):
        old.__version__ = found
        with pytest.raises(ImportError, match=rf"1\.5\.0 or newer \(found {re.escape(found)}\)"):
            imaris._piw()
    old.__version__ = "1.5.0"
    assert imaris._piw() is old
    assert imaris._version("1.2.0rc1") == (1, 2, 0) and imaris._version("2.0") == (2, 0)


def test_importing_the_module_imports_neither_piw_nor_h5py():
    code = (
        "import sys\n"
        "import petakit5d.tools\n"
        "import petakit5d.tools.imaris\n"
        "from petakit5d.tools import imaris_conversion_dataset, imaris_available\n"
        "imaris_available()\n"
        "print([m for m in ('parallel_imaris_writer', 'h5py') if sys.modules.get(m) is not None])\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "[]"


# ---------------------------------------------------------------------------------------------
# one task per volume (task_per_volume: PIW's cluster steps)
# ---------------------------------------------------------------------------------------------

not_windows = pytest.mark.skipif(
    os.name == "nt", reason="PIW's cluster steps for a time series need Linux or macOS"
)
LEFT = ["parameters.json", "parameters.mat"]


def ims_bytes(path):
    """an .ims file's groups, attributes and datasets, the compressed chunks as they are stored
    (all but where they lie in the file)"""
    import h5py

    out = {}
    with h5py.File(path, "r") as f:

        def visit(name, obj):
            out[name] = {k: np.asarray(v).tobytes() for k, v in obj.attrs.items()}
            if not isinstance(obj, h5py.Dataset):
                return
            out[name]["/shape"] = (obj.shape, obj.dtype.str, obj.chunks)
            if obj.chunks is None:
                out[name]["/values"] = obj[()].tobytes()
                return
            d = obj.id
            for i in range(d.get_num_chunks()):
                at = d.get_chunk_info(i).chunk_offset
                out[name][at] = d.read_direct_chunk(at)

        visit("/", f)
        f.visititems(visit)
    return out


def convert_volumes(path, fmt="tif", name="volumes", **kw):
    args = {
        "channel_patterns": ("CamA", "CamB"),
        "pixel_sizes": (0.2, 0.108, 0.108),
        "zarr_file": fmt == "zarr",
        "block_size": (16, 16, 16),
        "parse_cluster": False,
        "cpus_per_task": 2,
        "result_dir_name": name,
        "task_per_volume": True,
        **kw,
    }
    imaris.imaris_conversion_dataset(path, **args)
    return Path(path) / name / f"{first_name()}.ims"


@needs_piw
@not_windows
@pytest.mark.parametrize(
    ("fmt", "layout", "cls", "kw"),
    [
        ("tif", "matlab", "uint16", {}),
        ("tif", "matlab", "uint8", {"input_bbox": (3, 1, 2, 13, 31, 22)}),
        ("zarr", "matlab", "uint16", {"process_block_size": (8, 16, 16)}),
        ("zarr", "native", "uint16", {"input_bbox": (3, 1, 2, 13, 31, 22)}),
        ("zarr", "native", "uint8", {"local_worker_num": 2}),
    ],
)
def test_a_task_per_volume_gives_the_one_process_file(tmp_path, fmt, layout, cls, kw):
    # three time points x two channels; every attribute, histogram, thumbnail and compressed
    # chunk equal, and the same files beside it
    make = series(fmt, nt=3, cls=cls, layout=layout, stamps=[0, 700, 1900], tag="tv")
    path = dataset(tmp_path, make)
    workers = kw.pop("local_worker_num", 1)
    a = convert(path, fmt, **kw)
    b = convert_volumes(path, fmt, local_worker_num=workers, **kw)
    x, y = ims_bytes(a), ims_bytes(b)
    assert sorted(x) == sorted(y)
    for name in x:
        assert x[name] == y[name], name
    assert sorted(p.name for p in b.parent.iterdir()) == sorted(p.name for p in a.parent.iterdir())
    lines = [(p.parent / "timepoints.txt").read_text() for p in (a, b)]
    assert lines[0] == lines[1]


def volume_dataset(path, name="volumes"):
    """the dataset as the wrapper gives it to the volume tasks, planned"""
    out = Path(path) / name / f"{first_name()}.ims"
    out.parent.mkdir()
    options = imaris._piw_options(
        [path],
        ["CamA", "CamB"],
        zarr_file=False,
        pixel_sizes=[0.2, 0.108, 0.108],
        block_size=[16, 16, 16],
        input_bbox=None,
        input_axes="yxz",
        process_block_size=None,
    )
    d = imaris._VolumeDataset(str(out)[: -len(".ims")] + "_u7.ims", str(out), options)
    d.plan()
    assert d.error == "" and len(d.done) == 4
    return d


@needs_piw
@not_windows
def test_a_killed_volume_task_is_run_again_to_the_same_file(tmp_path):
    path = dataset(tmp_path, series("tif", tag="kt"))
    want = ims_bytes(convert(path))
    d = volume_dataset(path)
    imaris.convert_volume_to_ims(d.workdir, 0, d.done[0])
    # the process of task 1 is killed while it converts
    code = (
        "import os, signal, sys\n"
        "import parallel_imaris_writer as piw\n"
        "def kill(*_): os.kill(os.getpid(), signal.SIGKILL)\n"
        "piw.cluster_task(sys.argv[1], 'convert', 1, progress=kill)\n"
    )
    r = subprocess.run([sys.executable, "-c", code, d.workdir], capture_output=True)
    assert r.returncode == -9, r.stderr
    # the other tasks run; the file is not finished while one is missing
    for i in (2, 3):
        imaris.convert_volume_to_ims(d.workdir, i, d.done[i])
    d.finish()
    assert "1 of 4 volumes were not converted" in d.error and "no result" in d.error
    assert first_name("CamB") in d.error
    assert not os.path.exists(d.out) and not os.path.exists(d.tmp)
    d.error = ""
    imaris.convert_volume_to_ims(d.workdir, 1, d.done[1])
    # (a volume that is in the file already is left as it is)
    os.remove(d.done[2])
    imaris.convert_volume_to_ims(d.workdir, 2, d.done[2])
    d.finish()
    assert d.error == "" and ims_bytes(d.out) == want
    d.clean("")
    assert sorted(p.name for p in Path(d.out).parent.iterdir()) == [
        f"{first_name()}.ims",
        "timepoints.txt",
    ]


@needs_piw
@not_windows
def test_a_killed_calls_volumes_are_not_used_by_the_next_call(tmp_path):
    # the calling process is killed once every volume is converted; then one volume is made again
    # (not the first, whose file gives the plan its start time) and the call is repeated with the
    # same uuid
    path = dataset(tmp_path, series("tif", tag="ku"))
    code = (
        "import os, signal, sys\n"
        "import parallel_imaris_writer as piw\n"
        "from petakit5d.tools import imaris\n"
        "piw.cluster_finish = lambda *a, **k: os.kill(os.getpid(), signal.SIGKILL)\n"
        "imaris.imaris_conversion_dataset(sys.argv[1], channel_patterns=('CamA', 'CamB'),\n"
        "    pixel_sizes=(0.2, 0.108, 0.108), block_size=(16, 16, 16), parse_cluster=False,\n"
        "    cpus_per_task=2, result_dir_name='volumes', task_per_volume=True, uuid='u7')\n"
    )
    r = subprocess.run([sys.executable, "-c", code, path], capture_output=True)
    assert r.returncode == -9, r.stderr
    (left,) = (Path(path) / "volumes").glob("*.volumes")
    assert re.fullmatch(re.escape(first_name()) + r"_u7_[0-9a-f]{8}\.volumes", left.name)
    assert len(list((left / "done").iterdir())) == 4
    write(f"{path}{first_name('CamB', 1)}.tif", volume(SHAPE, "uint16", "new", 1, 1), "tif")
    b = convert_volumes(path, uuid="u7")
    assert ims_bytes(b) == ims_bytes(convert(path))
    assert left.is_dir()  # (another call's: it can still be running)


@needs_piw
@not_windows
def test_two_calls_with_one_uuid_leave_each_other_alone(tmp_path, monkeypatch):
    # the second call, with other voxel sizes, runs while the first one is about to finish
    path = dataset(tmp_path, series("tif", tag="tc"))
    piw = imaris._piw()
    finish = piw.cluster_finish
    sizes = (0.4, 0.2, 0.2)
    folders = []

    def second_call_first(workdir, **kw):
        folders.append(workdir)
        if len(folders) == 1:
            convert_volumes(path, uuid="u7", pixel_sizes=sizes)
            assert os.path.isdir(workdir)
        return finish(workdir, **kw)

    monkeypatch.setattr(piw, "cluster_finish", second_call_first)
    b = convert_volumes(path, uuid="u7")
    assert len(set(folders)) == 2 and not any(map(os.path.exists, folders))
    # (the first file published is kept)
    assert ims_bytes(b) == ims_bytes(convert(path, pixel_sizes=sizes))
    assert sorted(p.name for p in b.parent.iterdir()) == [b.name, *LEFT, "timepoints.txt"]


@needs_piw
@not_windows
@pytest.mark.parametrize("workers", [1, 2])
def test_a_volume_that_keeps_failing_is_named_and_leaves_no_file(tmp_path, workers):
    path = dataset(tmp_path, series("zarr", layout="native", tag="kf"))
    bad = f"{first_name('CamB', 1)}.zarr"
    chunk = max(p for p in (Path(path) / bad).rglob("*") if p.name[0].isdigit() and p.is_file())
    chunk.write_bytes(chunk.read_bytes()[: chunk.stat().st_size // 2])
    markers = tmp_path / "markers"
    markers.mkdir()
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"tmpDir": str(markers)}))
    with pytest.raises(imaris.ImarisError, match="could not read") as e:
        convert_volumes(path, "zarr", local_worker_num=workers, config_file=str(config))
    assert e.value.identifier == "petakit5d:imaris:notConverted"
    assert "1 of 4 volumes were not converted" in str(e.value) and bad in str(e.value)
    assert sorted(p.name for p in (Path(path) / "volumes").iterdir()) == LEFT
    assert list(markers.iterdir()) == []


class FakeSteps(FakePIW):
    """the stand-in with PIW's cluster steps"""

    def __init__(self):
        super().__init__()
        self.fail = {}
        self.finished = []

    def cluster_plan(self, workdir, file_name=None, **kw):
        self.calls.append({"workdir": workdir, "file_name": file_name, **kw})
        files = self.find_input_files(kw["folders"], kw["channel_patterns"], kw["reader"])
        Path(workdir).mkdir(parents=True)
        return {"channels": len(files), "tasks": len(files) * len(files[0])}

    def cluster_task(self, workdir, stage, index, num_threads=None):
        self.calls.append({"stage": stage, "index": index, "num_threads": num_threads})
        if self.fail.get(index, 0) > 0:
            self.fail[index] -= 1
            raise RuntimeError(f"volume {index} is truncated")
        return {"bytes": 1, "convert_seconds": 0.0, "place_seconds": 0.0}

    def cluster_finish(self, workdir, num_threads=None):
        plan = next(c for c in self.calls if c.get("workdir") == workdir)
        self.finished.append(workdir)
        Path(plan["file_name"]).write_bytes(b"ims")


@pytest.fixture
def fake_steps(monkeypatch):
    fake = FakeSteps()
    monkeypatch.setattr(imaris, "_piw", lambda: fake)
    return fake


# ---------------------------------------------------------------------------------------------
# files of different sizes with a box, files that change meanwhile, and PIW from several threads
# ---------------------------------------------------------------------------------------------

BOX = (3, 1, 2, 13, 31, 22)
# the size (z, y, x) of the files that differ from SHAPE
OTHER = {"wider": (20, 40, 48), "higher": (20, 50, 32), "smaller": (15, 36, 27)}


def sizes_series(shape, which="time", cls="uint16", fmt="tif", layout="matlab", tag="sz"):
    """two time points x two channels; the second time point or channel, or one file, of another
    size (y, x or z)"""
    ext = "zarr" if fmt == "zarr" else "tif"

    def make(folder):
        for t in range(2):
            for c, cam in enumerate(CAMS):
                other = {"time": t == 1, "channel": c == 1, "file": t == c == 1}[which]
                a = volume(shape if other else SHAPE, cls, tag, t, c)
                write(Path(folder) / f"{first_name(cam, t)}.{ext}", a, fmt, layout)

    return make


def assert_volumes(out, shape, which="time", cls="uint16", box=BOX, tag="sz"):
    """every voxel of every channel and time point is the input's in the box"""
    cut = tuple(slice(box[q], box[q + 3]) for q in range(3))
    for t in range(2):
        for c in range(2):
            other = {"time": t == 1, "channel": c == 1, "file": t == c == 1}[which]
            want = volume(shape if other else SHAPE, cls, tag, t, c)[cut]
            np.testing.assert_array_equal(read_volume(out, t, c), want, f"t {t}, c {c}")


@needs_piw
@pytest.mark.parametrize("cls", ["uint8", "uint16", "uint32", "single"])
def test_a_box_of_tiff_files_of_different_sizes(tmp_path, cls):
    # PIW 1.2.0 to 1.4.0 scrambled every file whose height or width was not the first one's (of a
    # 2D file: height), without an error. Three time points x two channels, each file of its own
    # size, and four 2D files; the .ims (attributes, histograms, thumbnail, chunks) is the one of
    # the files cropped to the box first
    shapes = [SHAPE, *OTHER.values(), (31, 77, 65), (13, 31, 22)]
    images = [(1, *s) for s in ((40, 32), (50, 32), (36, 32), (40, 48))]
    names = [(cam, t) for t in range(3) for cam in CAMS]
    for name, sizes, files, box, process in (
        ("3d", shapes, names, BOX, None),
        ("reversed", shapes[::-1], names, BOX, (8, 16, 16)),
        ("2d", images, [("CamA", t) for t in range(4)], (0, 1, 2, 1, 31, 22), None),
    ):
        whole, cropped = [dataset(tmp_path, lambda f: None, f"{name}_{q}") for q in "wc"]
        cut = tuple(slice(box[q], box[q + 3]) for q in range(3))
        vols = [
            volume(s, cls, "ds", t, CAMS.index(cam))
            for s, (cam, t) in zip(sizes, files, strict=True)
        ]
        for (cam, t), v in zip(files, vols, strict=True):
            for path, a in ((whole, v), (cropped, v[cut])):
                f = f"{path}{first_name(cam, t)}.tif"
                write(f, a[0] if name == "2d" else a, "tif")
                os.utime(f, (1.7e9 + t, 1.7e9 + t))  # (the start time is the first file's)
        kw = {"channel_patterns": tuple(dict.fromkeys(c for c, _ in files))}
        kw["process_block_size"] = process
        out = convert(whole, input_bbox=box, **kw)
        for (cam, t), v in zip(files, vols, strict=True):
            got = read_volume(out, t, CAMS.index(cam))
            np.testing.assert_array_equal(got, v[cut], f"{name}, {cam}, t {t}")
        assert ims_bytes(out) == ims_bytes(convert(cropped, **kw)), name


@needs_piw
@pytest.mark.skipif(sys.platform != "linux", reason="file names of two cases (.tif, .TIF)")
@pytest.mark.parametrize("shape", [SHAPE, OTHER["wider"]])
@pytest.mark.parametrize("first", [0, 1])
def test_files_named_in_upper_case_convert_with_a_box(tmp_path, shape, first):
    # (MATLAB's list of the files, *tif, doesn't have them; PIW takes them)
    path = dataset(tmp_path, sizes_series(shape))
    for cam in CAMS:
        name = Path(path) / f"{first_name(cam, first)}.tif"
        name.rename(name.with_suffix(".TIF"))
    imaris.imaris_conversion_dataset(
        path, channel_patterns=CAMS, input_bbox=BOX, parse_cluster=False, cpus_per_task=2
    )
    (out,) = (Path(path) / "imaris").glob("*.ims")
    assert_volumes(out, shape)


@needs_piw
@pytest.mark.parametrize("box", [None, BOX])
def test_a_tiff_file_replaced_by_another_size_during_the_conversion_fails(
    tmp_path, monkeypatch, box
):
    # (PIW 1.4.0 and earlier read it with the size it had, and scrambled it)
    piw = imaris._piw()
    shape = (48, 400, 400)
    noise = np.random.default_rng(0).integers(0, 60000, shape, dtype=np.uint16)

    def make(folder):
        for t in range(3):
            for cam in CAMS:
                write(Path(folder) / f"{first_name(cam, t)}.tif", noise, "tif")

    path = dataset(tmp_path, make)
    other = tmp_path / "other.tif"
    write(other, np.zeros((48, 420, 440), np.uint16), "tif")
    real, at = piw.convert_to_ims, []

    def replace_last(fraction, _bytes):
        if not at:
            os.replace(other, f"{path}{first_name('CamB', 2)}.tif")
        at.append(fraction)

    def convert_and_replace(*a, **kw):
        real(*a, **{**kw, "num_threads": 1}, progress=replace_last)

    monkeypatch.setattr(piw, "convert_to_ims", convert_and_replace)
    with pytest.raises(imaris.ImarisError, match="could not read") as e:
        convert(path, input_bbox=box and (0, 0, 0, 48, 390, 380))
    # (one thread needs longer for five volumes of noise than for the first report)
    assert at[0] < 5 / 6, at
    assert e.value.identifier == "petakit5d:imaris:notConverted"
    assert first_name("CamB", 2) in str(e.value)
    assert sorted(p.name for p in (Path(path) / "imaris").iterdir()) == LEFT


@needs_piw
@not_windows
@pytest.mark.parametrize("done", [False, True])
def test_a_file_written_again_between_the_volume_tasks_fails_the_conversion(
    tmp_path, monkeypatch, done
):
    # as by a run that still writes its results: PIW 1.4.0 and earlier mixed old and new images
    path = dataset(tmp_path, series("tif", tag="wa"))
    piw = imaris._piw()
    task, calls = piw.cluster_task, []

    def write_again(workdir, stage, index, **kw):
        if done and index == 3:
            task(workdir, stage, index, **kw)  # (its images are in the file already)
        if index == 3:
            f = f"{path}{first_name('CamB', 1)}.tif"
            write(f, volume(SHAPE, "uint16", "new", 1, 1), "tif")
            os.utime(f, (time.time() + 5,) * 2)  # (PIW compares whole seconds)
        calls.append(index)
        return task(workdir, stage, index, **kw)

    monkeypatch.setattr(piw, "cluster_task", write_again)
    with pytest.raises(imaris.ImarisError, match="was changed after") as e:
        convert_volumes(path)
    assert e.value.identifier == "petakit5d:imaris:notConverted"
    assert first_name("CamB", 1) in str(e.value)
    assert "was changed after the conversion began. Convert the dataset again" in str(e.value)
    assert "workdir" not in str(e.value) and "touch" not in str(e.value)  # (PIW's own advice)
    assert calls == [0, 1, 2, 3]
    assert sorted(p.name for p in (Path(path) / "volumes").iterdir()) == LEFT
    # the call again converts the new images
    monkeypatch.undo()
    out = convert_volumes(path)
    np.testing.assert_array_equal(read_volume(out, 1, 1), volume(SHAPE, "uint16", "new", 1, 1))


@needs_piw
@pytest.mark.parametrize("layout", ["matlab", "native"])
def test_a_box_of_zarr_arrays_of_different_sizes(tmp_path, layout):
    path = dataset(tmp_path, sizes_series(OTHER["wider"], fmt="zarr", layout=layout))
    assert_volumes(convert(path, "zarr", input_bbox=BOX), OTHER["wider"])


@needs_piw
@not_windows
def test_volume_tasks_of_tiff_files_of_different_sizes_with_a_box(tmp_path):
    path = dataset(tmp_path, sizes_series(OTHER["wider"]))
    assert_volumes(convert_volumes(path, input_bbox=BOX), OTHER["wider"])


def test_the_memory_of_volume_tasks_is_the_largest_files(tmp_path, fake_steps, monkeypatch):
    from petakit5d.jobs import framework

    monkeypatch.setattr(imaris, "_WINDOWS", False)
    asked = []
    monkeypatch.setattr(
        framework, "run_tasks", lambda i, o, t, **kw: asked.append(kw["mem_allocate"]) or []
    )
    for name, shape in (("a", OTHER["wider"]), ("b", SHAPE)):
        path = dataset(tmp_path, sizes_series(shape), name)
        with pytest.raises(imaris.ImarisError):
            convert_volumes(path, input_bbox=BOX)
        want = imaris._volume_task_memory(
            f"{path}{first_name(t=1)}.tif", False, BOX, None, (16, 16, 16)
        )
        assert asked[-1] == want
    assert asked[0] > asked[1]


def in_threads(*calls):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(len(calls)) as ex:
        return [f.result() for f in [ex.submit(c) for c in calls]]


@needs_piw
@not_windows
def test_two_threads_convert_two_datasets(tmp_path):
    # (PIW 1.4.0 put volumes of one plan into the other's file)
    for k in range(5):
        paths = [dataset(tmp_path, series("tif", nt=3, tag=f"p{q}{k}"), f"{q}{k}") for q in "ab"]
        outs = in_threads(*[lambda p=p: convert_volumes(p) for p in paths])
        for q, out in zip("ab", outs, strict=True):
            for t in range(3):
                for c in range(2):
                    want = volume(SHAPE, "uint16", f"p{q}{k}", t, c)
                    np.testing.assert_array_equal(read_volume(out, t, c), want)


@needs_piw
@not_windows
@pytest.mark.parametrize("workers", [1, 2])
def test_volume_tasks_of_two_datasets_keep_their_own_volumes(tmp_path, workers):
    # one process, and local workers, that take tasks of both plans one after another
    paths = [dataset(tmp_path, series("tif", nt=3, tag=f"q{q}"), q) for q in "ab"]
    imaris.imaris_conversion_dataset(
        paths,
        channel_patterns=("CamA", "CamB"),
        block_size=(16, 16, 16),
        parse_cluster=False,
        cpus_per_task=2,
        task_per_volume=True,
        local_worker_num=workers,
    )
    for q, p in zip("ab", paths, strict=True):
        for t in range(3):
            for c in range(2):
                got = read_volume(Path(p) / "imaris" / f"{first_name()}.ims", t, c)
                np.testing.assert_array_equal(got, volume(SHAPE, "uint16", f"q{q}", t, c))


@needs_piw
@not_windows
@pytest.mark.parametrize("by_volume", [False, True])
def test_a_folder_in_the_home_folder_keeps_the_axes(tmp_path, monkeypatch, by_volume):
    # '~/' is expanded before PIW gets the folder (files given to PIW with '~' would come out
    # with the axes of a C-order zarr turned)
    monkeypatch.setenv("HOME", str(tmp_path))
    dataset(tmp_path, series("zarr", layout="native", tag="hm"))
    imaris.imaris_conversion_dataset(
        "~/d/",
        channel_patterns=("CamA", "CamB"),
        zarr_file=True,
        block_size=(16, 16, 16),
        parse_cluster=False,
        cpus_per_task=2,
        task_per_volume=by_volume,
    )
    out = tmp_path / "d" / "imaris" / f"{first_name()}.ims"
    np.testing.assert_array_equal(read_volume(out, 1, 1), volume(SHAPE, "uint16", "hm", 1, 1))


@not_windows
def test_the_plan_gets_what_the_conversion_gets(tmp_path, fake_steps):
    path = dataset(tmp_path, series("tif", tag="pg"))
    args = [*AB, "pixelSizes", [0.1, 0.2, 10.5], "blockSize", [8, 4, 128]]
    args += ["inputBbox", [2, 3, 4, 11, 12, 13], *LOCAL]
    conv_matlab(path, *args)
    conv_matlab(path, *args, "resultDirName", "volumes", "taskPerVolume", True)
    one, plan, *tasks = fake_steps.calls
    del one["file_name"], one["num_threads"], plan["file_name"], plan["workdir"]
    assert plan == one
    assert [(t["stage"], t["index"]) for t in tasks] == [("convert", i) for i in range(4)]
    names = sorted(p.name for p in (Path(path) / "volumes").iterdir())
    assert names == [f"{first_name()}.ims", *LEFT, "timepoints.txt"]
    # an existing result is kept: nothing is planned
    conv_matlab(path, *args, "resultDirName", "volumes", "taskPerVolume", True)
    assert len(fake_steps.calls) == 6 and len(fake_steps.finished) == 1


@not_windows
def test_the_volumes_are_the_frameworks_tasks(tmp_path, fake_steps, monkeypatch):
    from petakit5d.jobs import framework

    calls = []

    def run(inputs, outputs, tasks, **kw):
        calls.append({"inputs": inputs, "outputs": outputs, **kw})
        for o in outputs:
            Path(o).touch()
        return [True] * len(tasks)

    monkeypatch.setattr(framework, "run_tasks", run)
    a = dataset(tmp_path, series("tif", tag="fa"), "a")
    b = dataset(tmp_path, series("tif", nt=1, tag="fb"), "b")
    conv_matlab([a, b], *AB, *LOCAL, "taskPerVolume", True, "localWorkerNum", 3)
    (c,) = calls
    # task i is time point i // 2, channel i % 2: PIW's order
    assert c["inputs"] == [
        f"{mp(p)}/{first_name(cam, t)}.tif"
        for p, nt in ((a, 2), (b, 1))
        for t in range(nt)
        for cam in CAMS
    ]
    assert len(set(map(os.path.basename, c["outputs"]))) == 6
    assert (c["local_worker_num"], c["cpus_per_task"], c["max_trial_num"]) == (3, 2, 1)
    raw = 20 * 40 * 32 * 2 / 2**30
    assert c["mem_allocate"] == pytest.approx(3.15 * raw)
    assert len(fake_steps.finished) == 2


NO_NODE = (
    "sbatch: error: Batch job submission failed: Requested node configuration is not available"
)


@pytest.fixture
def no_refusals():
    """no refusals of earlier calls in this process"""
    from petakit5d.jobs import alternatives, config, single

    def forget():
        single.reset()
        alternatives.reset()
        config.clear_cache()

    forget()
    yield
    forget()


@not_windows
@pytest.mark.parametrize("master", [False, True])
def test_a_refused_volume_does_not_throw_away_the_other_datasets(
    tmp_path, fake_steps, cluster_here, no_refusals, monkeypatch, master
):
    """all volumes but the last are converted when Slurm refuses its larger retry: the dataset
    that is whole is published, and the documented error names the other's refusal"""
    from petakit5d.jobs import cluster, framework

    a = dataset(tmp_path, series("tif", tag="ra"), "a")
    b = dataset(tmp_path, series("tif", tag="rb"), "b")
    logs = tmp_path / "logs"
    logs.mkdir()
    real, sleep, state = framework.run_tasks, cluster._sleep, {"n": 0}

    def run(inputs, outputs, tasks, **kw):
        state["outputs"] = outputs
        return real(inputs, outputs, tasks, **kw)

    def pause(t):
        state["n"] += 1
        assert state["n"] < 4000, "the call still runs"
        if state["n"] == 1:
            for o in state["outputs"][:-1]:
                Path(o).write_text("{}")
            cluster_here.fail("sbatch", NO_NODE)
        return sleep(t)

    monkeypatch.setattr(framework, "run_tasks", run)
    monkeypatch.setattr(cluster, "_sleep", pause)
    if master:
        # (the last volume's own task fails here too)
        fake_steps.fail = {3: 100}
    with pytest.raises(imaris.ImarisError, match="not written") as e:
        conv_matlab([a, b], *AB, "masterCompute", master, "jobLogDir", str(logs),
                    "taskPerVolume", True, "cpusPerTask", 2)  # fmt: skip
    assert e.value.identifier == "petakit5d:imaris:notConverted"
    said = str(e.value)
    assert "1 of 2" in said and f"{b}imaris/" in mp(said) and f"{a}imaris/" not in mp(said)
    if not master:
        assert "Requested node configuration is not available" in said
        assert "are kept" not in said, "the converted volumes of b are discarded"
    assert len(fake_steps.finished) == 1
    names = sorted(p.name for p in (Path(a) / "imaris").iterdir())
    assert names == [f"{first_name()}.ims", *LEFT, "timepoints.txt"]
    assert sorted(p.name for p in (Path(b) / "imaris").iterdir()) == LEFT


@not_windows
def test_refused_volumes_raise_the_documented_error(
    tmp_path, fake_steps, cluster_here, no_refusals
):
    path = dataset(tmp_path, series("tif", tag="ra"), "a")
    (tmp_path / "logs").mkdir()
    cluster_here.fail("sbatch", NO_NODE)
    with pytest.raises(imaris.ImarisError, match="node configuration is not available") as e:
        conv_matlab(path, *AB, "masterCompute", False, "jobLogDir", str(tmp_path / "logs"),
                    "taskPerVolume", True)  # fmt: skip
    assert e.value.identifier == "petakit5d:imaris:notConverted"


@not_windows
@pytest.mark.parametrize("fits", [False, True])
def test_one_volume_that_does_not_fit_this_job_gets_a_job_s_tries(
    tmp_path, fake_steps, cluster_here, no_refusals, monkeypatch, fits
):
    from petakit5d.jobs import framework

    for name, value in (("JOB_ID", "77"), ("CPUS_ON_NODE", "1"), ("MEM_PER_NODE", "1024")):
        monkeypatch.setenv(f"SLURM_{name}", value)
    monkeypatch.setattr(imaris, "_volume_task_memory", lambda *a: 0.5 if fits else 200.0)
    tries = []

    def run(inputs, outputs, tasks, **kw):
        tries.append(kw.get("max_trial_num"))
        for o in outputs:
            Path(o).touch()
        return [True] * len(tasks)

    monkeypatch.setattr(framework, "run_tasks", run)
    path = dataset(tmp_path, series("tif", nt=1, cams=("CamA",), tag="on"), "a")
    (tmp_path / "logs").mkdir()
    conv_matlab(path, "channelPatterns", ["CamA"], "masterCompute", True, "jobLogDir",
                str(tmp_path / "logs"), "taskPerVolume", True, "cpusPerTask", 1)  # fmt: skip
    assert tries == [1 if fits else None]


def test_a_volume_that_is_done_is_not_converted_again(tmp_path, fake_steps):
    done = tmp_path / "v.done"
    imaris.convert_volume_to_ims("w", 3, str(done))
    imaris.convert_volume_to_ims("w", 3, str(done))
    assert [c["index"] for c in fake_steps.calls] == [3]
    assert [p.name for p in tmp_path.iterdir()] == ["v.done"]


def test_the_memory_of_a_volume_task(monkeypatch):
    monkeypatch.setattr(imaris, "_size_yxz", lambda p: [2048, 1024, 4096])  # 16 GB of uint16
    monkeypatch.setattr(imaris, "_volume_task_class", lambda p, z: "uint16")

    def memory(path, zarr_file, box, process, block=(64, 64, 64)):
        return imaris._volume_task_memory(path, zarr_file, box, process, block)

    assert memory("v", True, None, None) == pytest.approx(16 + 1.15 * 16 + 8)
    assert memory("v", True, None, (512, 1024, 512)) == pytest.approx(0.5 + 1.15 * 16 + 8)
    assert memory("v", False, None, (512, 1024, 512)) == pytest.approx(2 + 1.15 * 16 + 8)
    box = (0, 0, 0, 1024, 1024, 1024)
    assert memory("v", True, box, None) == pytest.approx(2 + 1.15 * 2 + 2)
    # a TIFF file's planes (2048 x 1024) are read whole and then cropped
    box = (0, 0, 0, 1024, 512, 512)
    assert memory("v", True, box, None) == pytest.approx(0.5 + 1.15 * 0.5 + 0.5)
    assert memory("v", False, box, None) == pytest.approx(4 + 1.15 * 0.5 + 4)
    assert memory("v", True, box, (256, 512, 256)) == pytest.approx(0.0625 + 1.15 * 0.5 + 0.5)
    assert memory("v", False, box, (256, 512, 256)) == pytest.approx(1 + 1.15 * 0.5 + 1)
    # the writer rounds a piece up to whole blocks, and holds no more than the volume
    assert memory("v", True, None, (8, 8, 8)) == memory("v", True, None, (64, 64, 64))
    a = memory("v", True, None, (64, 1024, 512), (200, 1024, 300))
    assert a == pytest.approx(200 * 1024 * 600 * 2 / 2**30 + 1.15 * 16 + 8)
    assert memory("v", False, None, (8, 8, 8)) == pytest.approx(0.25 + 1.15 * 16 + 8)
    whole = memory("v", True, None, None)
    assert memory("v", True, None, (4096, 2048, 1024), (300, 300, 300)) == whole
    assert memory("v", True, None, (4000, 2000, 1000), (300, 300, 300)) == whole


def peak_of_a_volume_task(path, **kw):
    """GB (2^30) of a conversion with one volume: the process's memory and its part in /dev/shm"""
    code = (
        "import glob, json, os, sys, threading, time\n"
        "from petakit5d.tools import imaris\n"
        "peak, stop = [0], threading.Event()\n"
        "def watch():\n"
        "    while not stop.wait(0.005):\n"
        "        part = 0\n"
        "        for f in glob.glob(f'/dev/shm/piw_part_{os.getpid()}_*'):\n"
        "            try: part += os.path.getsize(f)\n"
        "            except OSError: pass\n"
        "        rss = int(open('/proc/self/statm').read().split()[1])\n"
        "        rss *= os.sysconf('SC_PAGE_SIZE')\n"
        "        peak[0] = max(peak[0], rss + part)\n"
        "kw = json.loads(sys.argv[2])\n"
        "t = threading.Thread(target=watch); t.start()\n"
        "try: imaris.imaris_conversion_dataset(sys.argv[1], channel_patterns=['CamA'],\n"
        "    parse_cluster=False, task_per_volume=True, **kw)\n"
        "finally: stop.set(); t.join()\n"
        "print('PEAK', peak[0])\n"
    )
    r = subprocess.run(
        [sys.executable, "-c", code, path, json.dumps(kw)], capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr
    return int(re.search(r"PEAK (\d+)", r.stdout).group(1)) / 2**30


@needs_piw
@pytest.mark.slow
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
@pytest.mark.parametrize(
    ("depth", "process", "block"),
    [
        (200, None, 64),
        (100, None, 64),
        (200, (64, 64, 64), 64),
        (100, (64, 64, 64), 64),
        (200, (8, 8, 8), 64),  # (the writer's pieces are whole blocks)
        (200, (64, 64, 64), 200),
    ],
)
def test_a_box_of_a_tiff_file_fits_the_memory_asked_for(tmp_path, depth, process, block):
    # 1.6 GB of planes for a box of 25 MB
    path = dataset(tmp_path, lambda d: None)
    f = f"{path}{first_name()}.tif"
    write(f, np.random.default_rng(1).integers(0, 65535, (200, 2048, 2048), np.uint16), "tif")
    box = (0, 0, 0, depth, 256, 256)
    blocks = (block, block, block)
    peak = peak_of_a_volume_task(
        path, input_bbox=box, process_block_size=process, block_size=blocks
    )
    asked = imaris._volume_task_memory(f, False, box, process, blocks)
    print(f"peak {peak:.2f} GB, asked for {asked:.2f} GB")
    assert peak < asked


@not_windows
def test_volume_tasks_that_fail_once_on_the_cluster_are_tried_again(
    tmp_path, fake_steps, monkeypatch
):
    # the framework's tries (here in this process): the second one converts the volume
    from petakit5d.jobs import framework

    real = framework.run_tasks

    def run(*a, **kw):
        assert "max_trial_num" not in kw
        # (no wait for the marker the failed try leaves)
        return real(*a, **{**kw, "parse_cluster": False, "unit_wait_time": 0})

    monkeypatch.setattr(framework, "run_tasks", run)
    monkeypatch.setattr(
        "petakit5d.jobs.slurm.check_slurm_cluster",
        lambda *a: type("C", (), {"parse_cluster": True})(),
    )
    fake_steps.fail = {2: 1}
    path = dataset(tmp_path, series("tif", tag="tr"))
    conv_matlab(path, *AB, "taskPerVolume", True)
    assert [c["index"] for c in fake_steps.calls if "index" in c] == [0, 1, 2, 3, 2]
    names = sorted(p.name for p in (Path(path) / "imaris").iterdir())
    assert names == [f"{first_name()}.ims", *LEFT, "timepoints.txt"]


@not_windows
def test_a_failed_dataset_does_not_stop_the_others(tmp_path, fake_steps, monkeypatch):
    a = dataset(tmp_path, series("tif", nt=1, tag="da"), "a")
    b = dataset(tmp_path, series("tif", nt=1, tag="db"), "b")
    plan = fake_steps.cluster_plan

    def broken(workdir, **kw):
        if workdir.startswith(mp(a)):
            raise ValueError("no plan")
        return plan(workdir, **kw)

    monkeypatch.setattr(fake_steps, "cluster_plan", broken)
    with pytest.raises(imaris.ImarisError, match="1 of 2 Imaris files.*no plan") as e:
        conv_matlab([a, b], *AB, *LOCAL, "taskPerVolume", True)
    assert e.value.identifier == "petakit5d:imaris:notConverted"
    assert sorted(p.name for p in (Path(a) / "imaris").iterdir()) == LEFT
    assert (Path(b) / "imaris" / f"{first_name()}.ims").is_file()


@pytest.mark.skipif(os.name == "nt", reason="The fake Slurm needs a POSIX shell.")
def test_volume_jobs_that_leave_nothing_make_the_wrapper_raise(tmp_path, fake_steps, cluster_here):
    # cluster mode through the framework's own loop (the fake Slurm's jobs run nothing): one job
    # per volume, an error that names the volume, and neither the working folder nor a marker
    path = dataset(tmp_path, series("tif", tag="jv"))
    logs, tmp = tmp_path / "logs", tmp_path / "tmp"
    logs.mkdir()
    tmp.mkdir()
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"maxTrialNum": 1, "tmpDir": str(tmp)}))
    with pytest.raises(imaris.ImarisError, match="4 of 4 volumes were not converted") as e:
        conv_matlab(
            path,
            *AB,
            "masterCompute",
            False,
            "jobLogDir",
            str(logs),
            "configFile",
            str(config),
            "taskPerVolume",
            True,
        )
    assert e.value.identifier == "petakit5d:imaris:notConverted"
    assert cluster_here.call_count("sbatch") == 4 and fake_steps.finished == []
    assert sorted(p.name for p in (Path(path) / "imaris").iterdir()) == LEFT
    assert list(tmp.glob("*.tmp")) == []


@pytest.mark.parametrize("cls", ["single", "uint32"])
def test_volume_tasks_refuse_types_whose_file_would_differ(tmp_path, fake_steps, spy, cls):
    path = dataset(tmp_path, series("tif", nt=1, cls=cls, tag="ty"))
    with pytest.raises(imaris.ImarisError, match="uint8 and uint16|not run on Windows") as e:
        conv_matlab(path, *AB, *LOCAL, "taskPerVolume", True)
    assert e.value.identifier == "petakit5d:imaris:taskPerVolume"
    assert not (Path(path) / "imaris").exists() and spy == []
    conv_matlab(path, *AB, *LOCAL)  # (one process takes them)
    assert len(spy) == 1


def test_volume_tasks_are_refused_on_windows(tmp_path, fake_steps, spy, monkeypatch):
    monkeypatch.setattr(imaris, "_WINDOWS", True)
    path = dataset(tmp_path, series("tif", nt=1, tag="wi"))
    with pytest.raises(imaris.ImarisError, match="does not run on Windows") as e:
        conv_matlab(path, *AB, *LOCAL, "taskPerVolume", True)
    assert e.value.identifier == "petakit5d:imaris:taskPerVolume"
    assert not (Path(path) / "imaris").exists() and spy == []


@pytest.mark.parametrize("kw", [{"local_worker_num": 2}, {"local_worker_num": "2"}])
def test_local_workers_need_the_volume_tasks(tmp_path, fake_steps, spy, kw):
    path = dataset(tmp_path, series("tif", nt=1, tag="lw"))
    with pytest.raises(imaris.ImarisError, match="task_per_volume") as e:
        convert(path, **kw)
    assert e.value.identifier == "petakit5d:imaris:badValue" and spy == []


@pytest.mark.parametrize("value", [1, 2, "two", [1, 2]])
@pytest.mark.parametrize("more", [[], ["taskPerVolume", False]])
def test_matlabs_call_ignores_local_workers_without_the_volume_tasks(
    tmp_path, fake_steps, spy, value, more
):
    # (KeepUnmatched: MATLAB's wrapper has no such parameter)
    path = dataset(tmp_path, series("tif", nt=1, tag="lw"))
    conv_matlab(path, *AB, *LOCAL, "localWorkerNum", value, *more)
    assert len(spy) == 1 and len(spy[0]["tasks"]) == 1 and "local_worker_num" not in spy[0]


def test_the_command_line_reads_the_local_workers():
    from petakit5d.params.registry import REGISTRY

    spec = REGISTRY.find("XR_imaris_conversion_data_wrapper")
    assert spec.bind_strings(["d", "localWorkerNum", "3"])["local_worker_num"] == 3


@needs_piw
@pytest.mark.cluster
@pytest.mark.slow
def test_volume_jobs_give_the_one_process_file():
    import shutil
    import uuid

    scratch = os.environ.get("PETAKIT5D_TEST_SLURM_SCRATCH")
    if not scratch or not os.path.isdir(scratch):
        pytest.skip("PETAKIT5D_TEST_SLURM_SCRATCH names no folder")
    root = Path(scratch) / f"pk5d_ims_test_{uuid.uuid4().hex[:12]}"
    root.mkdir()
    try:
        path = dataset(root, series("zarr", layout="native", tag="cl"))
        (root / "logs").mkdir()
        a = convert(path, "zarr")
        b = convert_volumes(
            path,
            "zarr",
            parse_cluster=True,
            master_compute=False,
            cpus_per_task=1,
            job_log_dir=str(root / "logs"),
            config_file=os.environ["PETAKIT5D_TEST_SLURM_CONFIG"],
        )
        assert ims_bytes(a) == ims_bytes(b)
        # (the volumes were converted by jobs: the master computes none)
        logs = [f.read_text() for f in (root / "logs").rglob("job_*.out")]
        assert sum(t.count(" done in ") for t in logs) >= 4, logs
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------------------------------------
# one task per volume without being asked for it (task_per_volume=None), and the free space
# ---------------------------------------------------------------------------------------------


def job_settings(tmp_path, config=None, **kw):
    """run_tasks' settings of a wrapper call with the defaults and a config file"""
    file = ""
    if config is not None:
        file = str(tmp_path / "config.json")
        Path(file).write_text(json.dumps(config))
    call = {"cpus_per_task": 24, "parse_cluster": True, "config_file": file, **kw}
    return imaris._run_settings(call)


@pytest.mark.parametrize(
    ("config", "call", "volumes", "datasets", "want"),
    [
        # (CPUs of a job, jobs at once, volumes at once in a job, batches)
        ({}, {}, 400, 1, (8, 12, 1, 400)),
        ({}, {}, 5, 1, (8, 5, 1, 5)),
        ({"maxJobNum": 5000}, {}, 400, 1, (8, 12, 1, 400)),
        ({"maxJobNum": 5}, {}, 400, 1, (8, 5, 1, 400)),
        ({}, {"cpus_per_task": 4}, 400, 1, (4, 12, 1, 400)),
        # a volume of 120 GB fits 8 CPUs; one of 480 GB needs 24, so fewer jobs
        ({}, {"mem_allocate": 120.0}, 400, 1, (8, 12, 1, 400)),
        ({}, {"mem_allocate": 480.0}, 400, 1, (24, 4, 1, 400)),
        ({"minCPUNum": 24}, {}, 400, 1, (24, 4, 1, 400)),
        # whole nodes: three volumes at once in a job, at most 16 submissions
        ({"wholeNodeJob": True, "GNUparallel": True}, {}, 400, 1, (24, 4, 3, 15)),
        (
            {
                "wholeNodeJob": True,
                "GNUparallel": True,
                "runExtraTasks": True,
                "maxJobNum": 5000,
                "minBatchNum": 50,
            },
            {},
            400,
            1,
            (24, 4, 3, 15),
        ),  # fmt: skip
        # (a job's slots without whole nodes are for tasks whose memory the job holds together)
        ({"GNUparallel": True, "paraJobNum": 6}, {}, 400, 1, (8, 12, 1, 400)),
        ({"taskRunner": False}, {}, 400, 1, (8, 12, 1, 45)),
        # many datasets: no fewer jobs and CPUs than with one job per dataset
        ({}, {}, 200, 100, (8, 100, 1, 200)),
        ({}, {"cpus_per_task": 4}, 200, 100, (4, 100, 1, 200)),
        ({}, {"mem_allocate": 480.0, "cpus_per_task": 8}, 200, 60, (24, 20, 1, 200)),
    ],
)
def test_the_jobs_of_volumes_nobody_asked_for_are_few_and_small(
    tmp_path, config, call, volumes, datasets, want
):
    from petakit5d.jobs.cluster import job_shape

    s = imaris._volume_jobs(job_settings(tmp_path, config, **call), volumes, datasets)
    shape = job_shape(s, volumes)
    batches = -(-volumes // shape.task_batch_num)
    assert (shape.cpus_per_task, s["max_job_num"], shape.para_job_num, batches) == want
    # (the config file is in these settings already: its maxJobNum must not come back, nor the
    # environment's file, which run_tasks takes without a config file and Slurm options)
    assert s["config_file"] == "" and s["slurm_param"]


@pytest.mark.parametrize("value", [None, [], "5"])
def test_a_wrong_number_of_jobs_in_the_config_file_is_named(tmp_path, value):
    """(it was Python's "'<' not supported")"""
    settings = job_settings(tmp_path, {"maxJobNum": value})
    with pytest.raises(TypeError, match="The value of 'maxJobNum' .* is invalid: expected"):
        imaris._volume_jobs(settings, 400, 1)


def test_one_job_at_a_time_is_no_reason_to_split(tmp_path):
    assert imaris._volume_jobs(job_settings(tmp_path, {"maxJobNum": 1}), 400, 1) is None


@pytest.fixture
def on_a_cluster(monkeypatch, tmp_path):
    """Slurm is there, and run_tasks is recorded: each task's output is made"""
    from petakit5d.jobs import framework, slurm

    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setattr(
        slurm, "check_slurm_cluster", lambda *a: slurm.SlurmCheck(True, "", "", mp(logs))
    )
    calls = []

    def run(inputs, outputs, tasks, **kw):
        calls.append({"outputs": list(outputs), "tasks": list(tasks), **kw})
        for o in outputs:
            Path(o).write_text("{}")
        return [True] * len(tasks)

    run.real = framework.run_tasks
    monkeypatch.setattr(framework, "run_tasks", run)
    return calls


def way_taken(path, name="imaris"):
    """the parameters file's taskPerVolume (None: no such field, as in MATLAB's)"""
    return json.loads((Path(path) / name / "parameters.json").read_text()).get("taskPerVolume")


@not_windows
def test_volumes_are_tasks_by_default_on_a_cluster(tmp_path, fake_steps, on_a_cluster, capsys):
    path = dataset(tmp_path, series("tif", nt=3, tag="df"))
    conv_matlab(path, *AB)
    (c,) = on_a_cluster
    assert len(c["tasks"]) == 6 and (c["cpus_per_task"], c["max_job_num"]) == (8, 6)
    assert c["parse_cluster"] is True and c["mem_allocate"] > 0
    assert c["stop_without_output"] is True
    assert way_taken(path) is True and len(fake_steps.finished) == 1
    assert "one task per volume (6 volumes, 1 dataset), at most 6 jobs" in capsys.readouterr().out
    # the same call again keeps the result, and says nothing about a way
    conv_matlab(path, *AB, "taskPerVolume", [])
    assert len(on_a_cluster) == 2 and len(on_a_cluster[1]["tasks"]) == 1
    assert way_taken(path) == [] and "Imaris conversion:" not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("why", "says"),
    [
        ("off", ""),
        ("one volume", ""),
        ("no cluster", ""),
        ("config without jobs", ""),
        ("local pool", ""),
        ("windows", ""),
        ("single", "is of class single"),
        ("uint32", "is of class uint32"),
        ("no links", "takes no hard links"),
        ("one job", "maxJobNum"),
    ],
)
def test_what_can_not_be_split_goes_as_one_task(
    tmp_path, fake_steps, on_a_cluster, monkeypatch, capsys, why, says
):
    if os.name == "nt":
        says = ""  # (one task per dataset, whatever the volumes are)
    cls = why if why in ("single", "uint32") else "uint16"
    one = why == "one volume"
    path = dataset(tmp_path, series("tif", nt=1 if one else 2, cls=cls, tag="ws"))
    kw = {"channel_patterns": ("CamA",) if one else CAMS, "parse_cluster": why != "no cluster"}
    config = {
        "config without jobs": {"parseCluster": False},
        "local pool": {"clusterType": "parfor"},
        "one job": {"maxJobNum": 1},
    }.get(why)
    if config:
        kw["config_file"] = str(tmp_path / "c.json")
        Path(kw["config_file"]).write_text(json.dumps(config))
    if why == "off":
        kw["task_per_volume"] = False
    if why == "windows":
        monkeypatch.setattr(imaris, "_WINDOWS", True)
    if why == "no links":

        def link(*a, **k):
            raise OSError(95, "Operation not supported")

        monkeypatch.setattr(os, "link", link)
    imaris.imaris_conversion_dataset(path, **kw)
    (c,) = on_a_cluster
    assert len(c["tasks"]) == 1 and c["outputs"][0].endswith(".ims")
    assert c["cpus_per_task"] == 24 and "max_job_num" not in c
    assert way_taken(path) is (None if why == "no cluster" else False)
    out = capsys.readouterr().out
    assert says in out and ("one task per dataset, since" in out) == bool(says)
    assert sorted(p.name for p in (Path(path) / "imaris").iterdir()) == [
        f"{first_name()}.ims", *LEFT]  # fmt: skip


def split_that_fails(monkeypatch, fail):
    """run_tasks: the volumes' call does what ``fail(outputs, kw)`` does, the datasets' call runs
    here"""
    from petakit5d.jobs import framework

    real, calls = getattr(framework.run_tasks, "real", framework.run_tasks), []

    def run(inputs, outputs, tasks, **kw):
        calls.append(len(tasks))
        if outputs[0].endswith(".done"):
            fail(outputs, kw)
            return [os.path.exists(o) for o in outputs]
        return real(inputs, outputs, tasks, **{**kw, "parse_cluster": False})

    run.real = real
    monkeypatch.setattr(framework, "run_tasks", run)
    return calls


def refused(outputs, kw):
    from petakit5d.jobs.refusals import SlurmSubmitError

    e = SlurmSubmitError("Slurm refuses the jobs")
    e.tasks = tuple(range(len(outputs)))
    raise e


def unseen(outputs, kw):
    Path(kw["final_out_fullpath"]).write_text("node12")


def node_error(outputs, kw):
    for o in outputs:
        Path(imaris._done_error_file(o)).write_text("ModuleNotFoundError: no writer")


@not_windows
@pytest.mark.parametrize(
    ("fail", "says"),
    [
        (refused, "Slurm refuses the jobs"),
        (unseen, "node12 does not see the working folder"),
        (node_error, "no writer"),
        (lambda o, kw: None, "left no result"),
    ],
)
def test_volumes_whose_jobs_do_not_work_are_converted_as_one_task(
    tmp_path, fake_steps, on_a_cluster, monkeypatch, capsys, fail, says
):
    calls = split_that_fails(monkeypatch, fail)
    path = dataset(tmp_path, series("tif", tag="fb"))
    conv_matlab(path, *AB)
    assert calls == [4, 1]
    out = capsys.readouterr().out
    assert "did not work" in out and says in out
    assert way_taken(path) is False
    names = sorted(p.name for p in (Path(path) / "imaris").iterdir())
    assert names == [f"{first_name()}.ims", *LEFT, "timepoints.txt"]
    assert list((tmp_path / "logs").iterdir()) == []
    # asked for, it is an error
    with pytest.raises(imaris.ImarisError, match="volumes were not converted"):
        fail_asked = {refused: refused, node_error: node_error}.get(fail, lambda o, kw: None)
        split_that_fails(monkeypatch, fail_asked)
        conv_matlab(path, *AB, "taskPerVolume", True, "resultDirName", "asked")


@not_windows
def test_a_finish_that_fails_goes_as_one_task(tmp_path, fake_steps, on_a_cluster, monkeypatch):
    def broken(*a, **kw):
        raise RuntimeError("cannot link")

    monkeypatch.setattr(fake_steps, "cluster_finish", broken)
    calls = split_that_fails(monkeypatch, lambda o, kw: [Path(x).write_text("{}") for x in o])
    path = dataset(tmp_path, series("tif", tag="ff"))
    conv_matlab(path, *AB)
    assert calls == [4, 1] and way_taken(path) is False


@not_windows
def test_data_that_can_not_be_converted_raise_as_before(
    tmp_path, fake_steps, on_a_cluster, monkeypatch
):
    def fail(outputs, kw):
        for o in outputs[:-1]:
            Path(o).write_text("{}")
        Path(imaris._done_error_file(outputs[-1])).write_text("RuntimeError: a truncated chunk")

    calls = split_that_fails(monkeypatch, fail)
    path = dataset(tmp_path, series("tif", tag="bd"))
    with pytest.raises(imaris.ImarisError, match="1 of 4 volumes.*a truncated chunk"):
        conv_matlab(path, *AB)
    assert calls == [4]


@not_windows
def test_one_node_that_does_not_see_the_folder_does_not_end_the_split(
    tmp_path, fake_steps, on_a_cluster, monkeypatch, capsys
):
    # (also if no volume is done yet: a large one takes longer than a node looks for its folder)
    rounds = []

    def fail(outputs, kw):
        rounds.append(bool(kw["final_out_fullpath"]))
        if len(rounds) == 1:
            (Path(outputs[0]).parents[1] / imaris._SEEN).touch()
            unseen(outputs, kw)
        else:
            for o in outputs:
                Path(o).write_text("{}")

    calls = split_that_fails(monkeypatch, fail)
    path = dataset(tmp_path, series("tif", tag="on"))
    conv_matlab(path, *AB)
    assert rounds == [True, False] and calls == [4, 4] and way_taken(path) is True
    assert "other nodes do" in capsys.readouterr().out


def test_a_task_that_does_not_see_its_folder_says_so(tmp_path, fake_steps, monkeypatch):
    from petakit5d.jobs import files
    from petakit5d.jobs.tasks import job_process

    now = [0.0]
    monkeypatch.setattr(files, "_clock", lambda: now[0])
    late = tmp_path / "late"

    def pause(s):
        now[0] += s
        if now[0] > 60 and not late.exists():
            late.mkdir()

    monkeypatch.setattr(files, "_pause", pause)
    # (a folder that shows late is waited for)
    with job_process():
        imaris.convert_volume_to_ims(str(late), 1, str(tmp_path / "a.done"), str(tmp_path / "u"))
    assert (tmp_path / "a.done").exists() and not (tmp_path / "u").exists()
    assert [p.name for p in late.iterdir()] == [imaris._SEEN]
    gone = tmp_path / "gone"
    # (it raises: the job must not take the volumes of other jobs)
    with job_process(), pytest.raises(FileNotFoundError, match="not there on this node"):
        imaris.convert_volume_to_ims(str(gone), 1, str(gone / "b.done"), str(tmp_path / "u"))
    assert (tmp_path / "u").read_text() and len(fake_steps.calls) == 1
    # (nor does it leave a message, which would count as an error of the data, in a folder that
    # shows after all)
    slow = tmp_path / "slow"
    slow.mkdir()
    monkeypatch.setattr(imaris, "_seen", lambda folder: False)
    with job_process(), pytest.raises(FileNotFoundError):
        imaris.convert_volume_to_ims(str(slow), 1, str(slow / "b.done"), str(tmp_path / "u"))
    assert list(slow.iterdir()) == []


@pytest.mark.parametrize(("error", "ends"), [(ImportError, True), (RuntimeError, False)])
def test_a_fault_of_the_node_ends_the_job(tmp_path, fake_steps, monkeypatch, error, ends):
    # a job on a node without the writer must not try every volume there; an error of the data, or
    # any in the calling process, is only recorded
    from petakit5d.jobs.tasks import job_process

    def broken(*a, **kw):
        raise error("broken")

    monkeypatch.setattr(fake_steps, "cluster_task", broken)
    args = (str(tmp_path), 0, str(tmp_path / "a.done"), str(tmp_path / "u"))
    imaris.convert_volume_to_ims(*args)
    with job_process():
        if ends:
            with pytest.raises(error, match="broken"):
                imaris.convert_volume_to_ims(*args)
        else:
            imaris.convert_volume_to_ims(*args)
    assert "broken" in (tmp_path / "a.error.txt").read_text() and not (tmp_path / "u").exists()


@not_windows
@pytest.mark.parametrize("again", ["works", "fails"])
def test_a_volume_whose_jobs_were_killed_is_tried_again_before_all_is_given_up(
    tmp_path, fake_steps, on_a_cluster, monkeypatch, capsys, again
):
    def fail(outputs, kw):
        for o in outputs[:-1] if len(outputs) > 1 or again == "fails" else outputs:
            Path(o).write_text("{}")

    calls = split_that_fails(monkeypatch, fail)
    path = dataset(tmp_path, series("tif", tag="ta"))
    conv_matlab(path, *AB)
    assert calls == ([4, 1] if again == "works" else [4, 1, 1])
    assert way_taken(path) is (again == "works")
    out = capsys.readouterr().out
    assert "1 of 4 volumes did not work; these volumes are tried once more" in out
    assert ("converted as one task" in out) == (again == "fails")


@not_windows
def test_a_log_folder_that_takes_no_files_does_not_stop_the_conversion(
    tmp_path, fake_steps, on_a_cluster, monkeypatch
):
    # (one dataset is then converted in this process, which needs no such folder)
    def fail(outputs, kw):
        raise PermissionError(13, "Permission denied")

    calls = split_that_fails(monkeypatch, fail)
    path = dataset(tmp_path, series("tif", tag="lf"))
    conv_matlab(path, *AB)
    assert calls == [4, 1] and way_taken(path) is False
    with pytest.raises(PermissionError):
        conv_matlab(path, *AB, "taskPerVolume", True, "resultDirName", "asked")


@not_windows
def test_an_error_after_every_volume_is_done_keeps_them(
    tmp_path, fake_steps, on_a_cluster, monkeypatch
):
    def fail(outputs, kw):
        for o in outputs:
            Path(o).write_text("{}")
        raise PermissionError(13, "Permission denied")

    calls = split_that_fails(monkeypatch, fail)
    path = dataset(tmp_path, series("tif", tag="ld"))
    conv_matlab(path, *AB)
    assert calls == [4] and way_taken(path) is True


class LocalJobs(threading.Thread):
    """runs the jobs that the fake Slurm took, at most ``places`` at once, in the order of their
    submission; job ``kill`` (0-based) gets SIGKILL once a volume of it is done"""

    def __init__(self, fake, folder, places, kill=None):
        super().__init__(daemon=True)
        self.fake, self.folder, self.places, self.kill = fake, folder, places, kill
        self.lines, self.pending, self.running = [], [], {}
        self.most = 0
        self.over = threading.Event()
        # (the fixture's squeue doesn't know a job's comment (%k), by which the call counts them)
        squeue = fake.folder / "squeue"
        squeue.rename(fake.folder / "squeue_fixture")
        squeue.write_text(
            '#!/bin/sh\nD="$(dirname "$0")"\ncase "$*" in *%k*) ;; '
            '*) exec "$D/squeue_fixture" "$@" ;; esac\n'
            'for p in "$D"/state/*; do\n  id=${p##*/}; case "$id" in *.*|"*") continue ;; esac\n'
            '  read -r st < "$p"; [ "$st" = done ] && continue\n'
            '  read -r comment < "$D/comment_$id"; echo "$id|$st|$comment"\ndone\n'
        )
        squeue.chmod(0o755)

    def key(self, k):
        return f"{1000 + k}_{re.search(r'--array=([0-9]+)', self.lines[k]).group(1)}"

    def state(self, k, state):
        fn = self.fake.folder / "state" / self.key(k)
        tmp = fn.with_name(fn.name + ".tmp")
        tmp.write_text(state + "\n")
        os.replace(tmp, fn)

    def step(self):
        for line in self.fake.calls("sbatch")[len(self.lines) :]:
            self.lines.append(line)
            self.pending.append(len(self.lines) - 1)
            comment = re.search(r"--comment=(\S+)", line).group(1).strip("\"'")
            (self.fake.folder / f"comment_{self.key(self.pending[-1])}").write_text(comment + "\n")
            self.state(self.pending[-1], "PD")
        for k, p in list(self.running.items()):
            if k == self.kill and "done in" in (self.folder / f"job_{k}.txt").read_text():
                os.killpg(p.pid, signal.SIGKILL)
                self.kill = None
            if p.poll() is not None:
                del self.running[k]
                self.state(k, "done")
        cancelled = " ".join(self.fake.calls("scancel"))
        for k in list(self.pending):
            if self.key(k) in cancelled:
                self.pending.remove(k)
                self.state(k, "done")
        self.most = max(self.most, len(self.pending) + len(self.running))
        while self.pending and len(self.running) < self.places:
            self.start_job(self.pending.pop(0))

    def start_job(self, k):
        self.state(k, "R")
        job, task = self.key(k).split("_")
        env = dict(os.environ, SLURM_JOB_ID=job, SLURM_ARRAY_JOB_ID=job, SLURM_ARRAY_TASK_ID=task)
        cpus = re.search(r"--cpus-per-task=(\d+)", self.lines[k]).group(1)
        env.update(SLURM_MEM_PER_NODE="170000", SLURMD_NODENAME="testnode")
        env["SLURM_CPUS_PER_TASK"] = cpus
        with open(self.folder / f"job_{k}.txt", "w") as fh:
            self.running[k] = subprocess.Popen(
                ["bash", "-c", self.lines[k].split("--wrap=", 1)[1]],
                env=env,
                stdout=fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    def run(self):
        while not self.over.is_set():
            self.step()
            time.sleep(0.05)

    def end(self):
        self.over.set()
        self.join(30)
        for p in self.running.values():
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()


@needs_piw
@pytest.mark.skipif(sys.platform != "linux", reason="task runners are for Linux")
@pytest.mark.parametrize(
    ("kill", "named"),
    [(None, "call"), (1, "call"), (None, "environment"), (None, "both")],
)
def test_a_script_of_one_large_job_becomes_few_jobs_and_the_same_file(
    tmp_path, fake_slurm, monkeypatch, kill, named
):
    # the default call (24 CPUs a job) with 16 volumes and a config file that allows 5000 jobs:
    # as many jobs as may run at once, which convert all volumes between them (named: whether the
    # call names the config file or PETAKIT5D_CONFIG_FILE, or the call one and the variable another)
    for name in slurm_fake.SLURM_JOB_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(imaris, "VOLUME_JOBS", 3)
    path = dataset(tmp_path, series("zarr", nt=8, layout="native", tag="fj"))
    logs = tmp_path / "logs"
    logs.mkdir()
    config = tmp_path / "config.json"
    source = str(Path(imaris.__file__).parents[2])
    # (volumes that take longer than the call's look at the jobs, as real ones)
    slow = tmp_path / "slow"
    slow.mkdir()
    (slow / "sitecustomize.py").write_text(
        "import time\nimport petakit5d\nimport parallel_imaris_writer as piw\n"
        "real = piw.cluster_task\n"
        "def cluster_task(*a, **kw):\n    time.sleep(0.8)\n    return real(*a, **kw)\n"
        "piw.cluster_task = cluster_task\n"
    )
    launch = f"PYTHONPATH={slow}:{source} OMP_NUM_THREADS=1 {sys.executable}"
    config.write_text(
        json.dumps({"maxJobNum": 5000, "PythonLaunchStr": launch, "queryInterval": 0.5})
    )
    if named != "call":
        env = config if named == "environment" else tmp_path / "environment.json"
        if named == "both":
            env.write_text(config.read_text())
        monkeypatch.setenv("PETAKIT5D_CONFIG_FILE", str(env))
    jobs = LocalJobs(fake_slurm, tmp_path, 2, kill)
    jobs.start()
    try:
        imaris.imaris_conversion_dataset(
            path,
            channel_patterns=CAMS,
            pixel_sizes=(0.2, 0.108, 0.108),
            block_size=(16, 16, 16),
            zarr_file=True,
            master_compute=False,
            job_log_dir=str(logs),
            config_file="" if named == "environment" else str(config),
        )
    finally:
        jobs.end()
    print("\n".join(p.read_text() for p in sorted(tmp_path.glob("job_*.txt"))))
    assert all("--cpus-per-task=8 " in x for x in jobs.lines[:3])
    # never more than 3 at once: a job counts until it leaves the queue, also while it goes on with
    # other jobs' volumes
    assert jobs.most <= 3
    # (a killed job is replaced, and its volume converted again)
    assert len(jobs.lines) <= 3 + (0 if kill is None else 2)
    assert way_taken(path) is True
    got = Path(path) / "imaris" / f"{first_name()}.ims"
    assert ims_bytes(got) == ims_bytes(convert(path, "zarr", result_dir_name="one"))
    assert sorted(p.name for p in got.parent.iterdir()) == [got.name, *LEFT, "timepoints.txt"]
    assert not list(logs.glob("*.unseen"))


@needs_piw
@pytest.mark.skipif(sys.platform != "linux", reason="task runners are for Linux")
def test_volume_jobs_that_can_not_work_are_not_submitted_three_times_each(
    tmp_path, fake_slurm, monkeypatch, capsys
):
    # (every job ends at once, say its environment can't be activated: 48 submissions before)
    from petakit5d.jobs import cluster

    for name in slurm_fake.SLURM_JOB_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(imaris, "VOLUME_JOBS", 3)
    monkeypatch.setattr(cluster, "GRACE_AFTER_JOB", 3.0)
    path = dataset(tmp_path, series("zarr", nt=8, layout="native", tag="cw"))
    logs, ok = tmp_path / "logs", tmp_path / "ok"
    logs.mkdir()
    for cmd, text in (("sacct", "exit 1"), ("scontrol", 'echo "JobState=FAILED"')):
        (fake_slurm.folder / cmd).write_text(f"#!/bin/sh\n{text}\n")
        (fake_slurm.folder / cmd).chmod(0o755)
    save = imaris._save_parameters

    def fell_back(p, values, way):
        # (the one task per dataset finds nodes that work)
        ok.touch() if way == {"taskPerVolume": False} else None
        save(p, values, way)

    monkeypatch.setattr(imaris, "_save_parameters", fell_back)
    source = str(Path(imaris.__file__).parents[2])
    launch = f"[ -e {ok} ] && PYTHONPATH={source} OMP_NUM_THREADS=1 {sys.executable}"
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"PythonLaunchStr": launch, "queryInterval": 0.5}))
    jobs = LocalJobs(fake_slurm, tmp_path, 3)
    jobs.start()
    try:
        imaris.imaris_conversion_dataset(
            path,
            channel_patterns=CAMS,
            zarr_file=True,
            master_compute=False,
            job_log_dir=str(logs),
            config_file=str(config),
        )
    finally:
        jobs.end()
    out = capsys.readouterr().out
    assert "have all ended without an output" in out and "converted as one task" in out
    # (3 at once; a place that a job left before the others had ended was filled again)
    assert 4 <= len(jobs.lines) <= 7, len(jobs.lines)
    assert way_taken(path) is False
    assert (Path(path) / "imaris" / f"{first_name()}.ims").is_file()


@needs_piw
@pytest.mark.skipif(sys.platform != "linux", reason="task runners are for Linux")
def test_volumes_that_can_not_be_read_for_a_moment_have_their_other_tries(
    tmp_path, fake_slurm, monkeypatch, capsys
):
    # (storage that fails while the first jobs run: each volume's task leaves an error of the data)
    from petakit5d.jobs import cluster

    for name in slurm_fake.SLURM_JOB_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cluster, "GRACE_AFTER_JOB", 3.0)
    path = dataset(tmp_path, series("zarr", nt=2, layout="native", tag="cw"))
    logs = tmp_path / "logs"
    logs.mkdir()
    for cmd, text in (("sacct", "exit 1"), ("scontrol", 'echo "JobState=COMPLETED"')):
        (fake_slurm.folder / cmd).write_text(f"#!/bin/sh\n{text}\n")
        (fake_slurm.folder / cmd).chmod(0o755)
    volumes = sorted(Path(path).glob("*.zarr"))
    plan = imaris._VolumeDataset.plan

    def planned(self):
        plan(self)
        for v in volumes:
            v.chmod(0)

    monkeypatch.setattr(imaris._VolumeDataset, "plan", planned)

    class Jobs(LocalJobs):
        def step(self):
            super().step()
            if len(self.lines) >= len(volumes) and not self.pending and not self.running:
                for v in volumes:
                    v.chmod(0o755)

    source = str(Path(imaris.__file__).parents[2])
    config = tmp_path / "config.json"
    launch = f"PYTHONPATH={source} OMP_NUM_THREADS=1 {sys.executable}"
    config.write_text(json.dumps({"PythonLaunchStr": launch, "queryInterval": 0.5}))
    jobs = Jobs(fake_slurm, tmp_path, len(volumes))
    jobs.start()
    try:
        imaris.imaris_conversion_dataset(
            path,
            channel_patterns=CAMS,
            zarr_file=True,
            master_compute=False,
            job_log_dir=str(logs),
            config_file=str(config),
        )
    finally:
        jobs.end()
        for v in volumes:
            v.chmod(0o755)
        print(capsys.readouterr().out[-6000:])
    assert way_taken(path) is True and len(jobs.lines) > len(volumes)
    assert (Path(path) / "imaris" / f"{first_name()}.ims").is_file()


def free_bytes(monkeypatch, n):
    import shutil

    monkeypatch.setattr(shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(10**15, 0, n))


@pytest.mark.parametrize("by_volume", [False, True])
@pytest.mark.parametrize("fmt", ["tif", "zarr"])
def test_a_file_that_can_not_fit_is_refused_before_anything_is_made(
    tmp_path, fake_piw, monkeypatch, fmt, by_volume
):
    monkeypatch.setattr(imaris, "_WINDOWS", False)
    monkeypatch.setattr(imaris, "_compressed_share", lambda *a: 0.4)
    path = dataset(tmp_path, series(fmt, tag="sp"))
    need = 4 * np.prod(SHAPE) * 2 * 8 / 7 * 0.4
    kw = {"task_per_volume": by_volume}
    free_bytes(monkeypatch, 0.49 * need)
    with pytest.raises(imaris.ImarisError, match="are free there. Nothing was converted") as e:
        convert(path, fmt, **kw)
    assert e.value.identifier == "petakit5d:imaris:noSpace" and fake_piw.calls == []
    assert not (Path(path) / "imaris").exists()
    # (the message names the way out: the refusal is then the warning)
    assert "check_free_space=False" in str(e.value)
    if not by_volume:
        with pytest.warns(imaris.ImarisWarning, match="it may not fit"):
            convert(path, fmt, check_free_space=False, **kw)
        assert len(fake_piw.calls) == 1


def test_a_file_that_may_not_fit_warns(tmp_path, fake_piw, monkeypatch, recwarn):
    asked = []
    monkeypatch.setattr(imaris, "_compressed_share", lambda *a: asked.append(1) or 0.4)
    path = dataset(tmp_path, series("tif", tag="sw"))
    raw = 4 * np.prod(SHAPE) * 2 * 8 / 7
    free_bytes(monkeypatch, 0.45 * raw)
    with pytest.warns(imaris.ImarisWarning, match="it may not fit"):
        convert(path, "tif")
    recwarn.clear()
    # what the call removes first counts as free
    out = Path(path) / "imaris" / f"{first_name()}.ims"
    out.write_bytes(bytes(int(0.1 * raw)))
    convert(path, "tif", overwrite=True)
    free_bytes(monkeypatch, 0.55 * raw)
    convert(path, "tif", overwrite=True)
    # (enough for the uncompressed data: no sample is taken; a result that is kept takes nothing)
    asked.clear()
    free_bytes(monkeypatch, 1.3 * raw)
    convert(path, "tif", overwrite=True)
    free_bytes(monkeypatch, 0)
    convert(path, "tif")
    assert asked == [] and not [w for w in recwarn if "fit" in str(w.message)]


def test_a_free_space_that_is_not_told_or_is_made_stops_nothing(tmp_path, fake_piw, monkeypatch):
    import shutil

    monkeypatch.setattr(imaris, "_compressed_share", lambda *a: 0.4)
    path = dataset(tmp_path, series("tif", tag="st"))
    # overwrite removes what a killed call left in a folder of the result folder, too
    left = Path(path) / "imaris" / "a_1234.volumes"
    left.mkdir(parents=True)
    (left / "file").write_bytes(os.urandom(4 * int(np.prod(SHAPE)) * 2))
    free_bytes(monkeypatch, 100)
    convert(path, "tif", overwrite=True)
    # (a file system that doesn't tell its size: FUSE's default answer)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: shutil._ntuple_diskusage(0, 0, 0))
    convert(path, "tif", result_dir_name="other")
    assert len(fake_piw.calls) == 2


def test_a_free_space_that_can_not_be_read_stops_nothing(tmp_path, fake_piw, monkeypatch, capsys):
    import shutil

    def broken(p):
        raise OSError("no answer")

    monkeypatch.setattr(shutil, "disk_usage", broken)
    convert(dataset(tmp_path, series("tif", nt=1, tag="sn")))
    assert len(fake_piw.calls) == 1 and "could not be checked" in capsys.readouterr().out


@needs_piw
@pytest.mark.parametrize("fmt", ["tif", "zarr"])
@pytest.mark.parametrize("box", [None, (2, 40, 0, 42, 440, 390)])
def test_the_size_estimate_is_near_the_files(tmp_path, fmt, box):
    # half of each volume is noise, half is empty
    import h5py

    def make(folder):
        rng = np.random.default_rng(3)
        for t in range(2):
            a = np.zeros((48, 480, 400), np.uint16)
            a[:, :, :200] = rng.poisson(100 + 50 * t, (48, 480, 200))
            ext = "zarr" if fmt == "zarr" else "tif"
            write(Path(folder) / f"{first_name('CamA', t)}.{ext}", a, fmt, "native", (48, 64, 64))

    path = dataset(tmp_path, make)
    out = convert(path, fmt, channel_patterns=("CamA",), input_bbox=box)
    files = sorted(str(p) for p in Path(path).glob("*Cam*"))
    share = imaris._compressed_share(files, fmt == "zarr", box)
    with h5py.File(out) as h:
        level = h["DataSet/ResolutionLevel 0"]
        stored = [level[f"TimePoint {t}/Channel 0/Data"].id.get_storage_size() for t in range(2)]
    size = (48, 480, 400) if box is None else (40, 400, 390)
    assert share == pytest.approx(sum(stored) / (2 * 2 * np.prod(size)), rel=0.15)


def test_a_sample_of_small_volumes_and_single_planes(tmp_path):
    for shape in ((1, 40, 32), (3, 200, 70), (20, 40, 32)):
        a = volume(shape, "uint16", "sm")
        for fmt, layout in (("tif", "matlab"), ("zarr", "matlab"), ("zarr", "native")):
            f = tmp_path / f"{shape[0]}_{layout}.{'zarr' if fmt == 'zarr' else 'tif'}"
            write(f, a, fmt, layout)
            got = imaris._sample(str(f), fmt == "zarr", None)
            assert got.ndim == 3 and np.isin(got, a).all() and got.size <= a.size
            assert got.shape[0] == min(shape[0], 16)


def test_registration():
    from petakit5d.params.registry import REGISTRY

    spec = REGISTRY.find("XR_imaris_conversion_data_wrapper")
    assert spec.python_name == "petakit5d.tools.imaris.imaris_conversion_dataset"
    assert spec.param("cpusPerTask").default == 24
    assert spec.param("processBlockSize").python_only
    assert spec.param("taskPerVolume").python_only
    assert spec.param("taskPerVolume").default is None
    for value, want in ((True, True), (False, False), ([], ())):
        assert spec.bind_matlab(["d", "taskPerVolume", value])["task_per_volume"] == want
    assert spec.param("localWorkerNum").python_only
    assert spec.param("localWorkerNum").default == 1
    assert spec.param("checkFreeSpace").python_only
    assert spec.param("checkFreeSpace").default is True
    assert spec.bind_matlab(["d", "checkFreeSpace", False])["check_free_space"] is False
    kw = spec.bind_matlab(
        [
            "d",
            "pixelSizes",
            [0.108, 0.108, 0.2],
            "blockSize",
            [8, 16, 32],
            "inputBbox",
            [2, 3, 4, 11, 12, 13],
        ]
    )
    assert kw["pixel_sizes"] == (0.2, 0.108, 0.108)
    assert kw["block_size"] == (32, 8, 16)
    assert kw["input_bbox"] == (3, 1, 2, 13, 11, 12)


def test_matlab_size_check_prints_matlabs_sizes(tmp_path):
    path = dataset(tmp_path, odd_size_series("tif"))
    files = [f"{path}{first_name()}.tif", f"{path}{first_name(t=2)}.tif"]
    with pytest.raises(imaris.ImarisError, match=r"\[40 32 20\].*\[40 32 24\]"):
        imaris.check_image_sizes(files, None)
    with pytest.raises(imaris.ImarisError, match=r"inputBbox \[1 1 1 10 10 21\]"):
        imaris.check_image_sizes(files, (0, 0, 0, 21, 10, 10))
    imaris.check_image_sizes(files, (0, 0, 0, 20, 40, 32))
    imaris.check_image_sizes(files[:1], None)


def test_volume_is_the_matlab_form_of_the_case_data():
    # the inputs' (z, y, x) volumes are MATLAB's [40 32 20] images
    assert to_matlab(volume(SHAPE, "uint16", "s")).shape == (40, 32, 20)


def test_the_samples_of_data_with_a_period_are_not_copies_of_each_other(tmp_path):
    # (copies would compress to far less than the data: noise that repeats every 256 pixels)
    noise = np.random.default_rng(0).integers(0, 60000, (20, 80, 256), dtype=np.uint16)
    f = tmp_path / "v.zarr"
    write(f, np.tile(noise, (1, 1, 4)), "zarr", "native")
    got = imaris._sample(str(f), True, None)
    pieces = [got[..., k : k + 64] for k in range(0, 256, 64)]
    assert got.shape[2] == 256
    assert not any(np.array_equal(a, b) for i, a in enumerate(pieces) for b in pieces[:i])
