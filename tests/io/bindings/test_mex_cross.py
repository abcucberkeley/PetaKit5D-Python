"""The binding matrix against the MATLAB mex (cross_driver.py + matlab/io1_cross_mex.m).

Every case is written by the cpp-tiff and cpp-zarr packages and by the mex PetaKit5D uses, and
each side reads the other's files and compares bytes. MATLAB's side is one oracle case,
``io_cross.mex``: in one session ``pkpy_io_cross`` (``matlab/``) runs io1_cross_mex on the folder
``cross_driver.py prepare`` makes (the inputs and the packages' files: the case's ``Tree``
input) and returns results_mex.json and the files the mex wrote (by reference where they equal
a file of the same path already there: the packages' or, for the one-thread and writetiff
files, the mex's own). Its key holds the packages' bytes, so a package that
writes other bytes needs a new reference (``orun.sh tests/io/bindings/test_mex_cross.py``, then
``orun.sh -M``). The tests rebuild the folder from the golden store and run
``cross_driver.check`` on it, so they run wherever ``PETAKIT5D_GOLDEN_DIR`` is set (the cluster
suites) and skip in GitHub's CI. ``PETAKIT5D_IO1_CROSS_DIR`` adds finished matrix folders
(``results.json`` in each subfolder; the > 4 GB matrix of ``prepare --big`` is made that way,
see the module's driver). Every check must pass or be one of the known gaps below.
"""

import json
import os
import re
import shutil
from pathlib import Path

import pytest

from petakit5d.testing import oracle
from petakit5d.testing.cases import Case, In, InPath, Tree, Value, tree_hash

pytestmark = pytest.mark.oracle

CROSS_DIR = "PETAKIT5D_IO1_CROSS_DIR"
NO_STORE = (
    "the matrix's MATLAB side comes from the golden store (PETAKIT5D_GOLDEN_DIR, cluster only)"
)

# (check, case pattern) -> why it does not pass
KNOWN = [
    (
        "bytes_py_eq_mex",
        r"^t_",
        "cpp-tiff 1.8 writes each page's strip after its IFD, the mex (1.7.3) all strips first; "
        "same tags and voxels (content_py_eq_mex)",
    ),
    (
        "bytes_py1_eq_mex1",
        r"^t_",
        "cpp-tiff 1.8 writes each page's strip after its IFD, the mex (1.7.3) all strips first; "
        "same tags and voxels (content_py1_eq_mex1)",
    ),
    (
        "bytes_writetiff_eq_mex",
        r"^t_.*_none$",
        "writetiff 'none' goes through saveastiff (classic TIFF), not the mex",
    ),
    (
        "py_reads_writetiff",
        r"^t_u?int64_.*_none$",
        "saveastiff writes 64-bit integers as doubles (MATLAB quirk)",
    ),
    (
        "chunk_set_py_eq_mex",
        r"^z_(sparse_false|zeros|regions_zero)$",
        "Python skips all-zero chunks; writezarr writes them",
    ),
    (
        "chunk_set_py_eq_mex",
        r"^z_shard$",
        "Python shards only as Zarr v3; createzarr writes a v2 sharded layout",
    ),
    (
        "zarray_py_eq_mex",
        r"^z_shard$",
        "Python shards only as Zarr v3; createzarr writes a v2 sharded layout",
    ),
    ("zarr_python_reads_mex", r"^z_shard$", "zarr-python cannot read cpp-zarr's v2 sharded layout"),
    ("mex_size_of_py", r"^z_shard$", "getImageSize reads only .zarray (the Python file is v3)"),
    (
        "zarray_py2d_eq_mex",
        r"^z_2d$",
        "the package keeps 2D arrays 2D; PetaKit5D stores [ny, nx, 1]",
    ),
]


def _prepare(folder: Path) -> None:
    """what MATLAB reads: the inputs and the packages' files written with their default threads
    (py/, pydirect/); the one-thread files (py1/) are made where the tests check"""
    import cross_driver

    cross_driver.prepare(folder, subs=("py", "pydirect"), timing_file=False)


# the packages' files by their bytes (the Tree input hashes tiff and zarr by decoded content);
# its manifest.json also holds the versions of cpp-tiff, cpp-zarr and numpy, so a bump of any of
# them needs a new reference
CROSS = Tree(_prepare, "cross")
MEX = Case(
    "io_cross.mex",
    code="[o1, o2, o3, o4] = pkpy_io_cross(in{1}); out = {o1, o2, o3, o4};",
    args=[InPath("cross"), In("bytes")],
    nargout=4,
    inputs={"cross": CROSS, "bytes": Value(lambda: tree_hash(CROSS.local(), decoded=False))},
    files=False,
    helpers=["tests/io/bindings/matlab"],
)


@oracle.parametrize([MEX])
def test_matlab_side(case, tmp_path):
    """MATLAB's side ran without an error (the reference exists for this matrix and these bytes)"""
    if oracle.Store.from_env() is None:
        pytest.skip(NO_STORE)
    oracle.check(case, tmp_path)


def _link(src: Path, dst: Path) -> None:
    """dst as a link to src (no second copy of the input's few hundred MB), else a copy"""
    try:
        if src.is_dir():
            os.symlink(src, dst, target_is_directory=True)
        else:
            os.link(src, dst)
    except OSError:
        (shutil.copytree if src.is_dir() else shutil.copyfile)(src, dst)


def _store_records(folder: Path) -> list[dict]:
    """the matrix in folder: the prepared input (linked), the one-thread files, MATLAB's files
    from the store, then cross_driver.check"""
    import cross_driver
    import iobind_cases as ic

    if not oracle.Store.from_env().has(MEX.key()):
        pytest.fail(
            f"no MATLAB result of {MEX.id} for these packages' bytes and versions "
            f"({ic.versions()}; the key holds both) in the golden store: orun.sh "
            "tests/io/bindings/test_mex_cross.py, then orun.sh -M (about 0.45 GB per reference)",
            pytrace=False,
        )
    ref = oracle.reference(MEX)
    if ref.status != "ok":
        pytest.fail(f"MATLAB's side of {MEX.id} raised: see test_matlab_side", pytrace=False)
    results, names, data, same = ref.outputs
    src = CROSS.local()
    folder.mkdir(parents=True, exist_ok=True)
    for p in sorted(src.iterdir()):
        _link(p, folder / p.name)
    cross_driver.prepare(folder, subs=("py1",), inputs=False, timing_file=False)
    for n, b, s in zip(names.items, data.items, same.items, strict=True):
        f = folder / n.text()
        f.parent.mkdir(parents=True, exist_ok=True)
        if s.text():
            _link(folder / s.text(), f)
        else:
            f.write_bytes(b.data.tobytes(order="F"))
    (folder / "results_mex.json").write_text(results.text(), encoding="utf-8")
    return [dict(r, run="store") for r in cross_driver.check(folder)]


def _folder_records() -> list[dict]:
    """the records of the folders PETAKIT5D_IO1_CROSS_DIR holds, made with the installed
    packages (the known gaps are those of these versions)"""
    import iobind_cases as ic

    folder = os.environ.get(CROSS_DIR)
    if not folder:
        return []
    now = {k: v for k, v in ic.versions().items() if k != "numpy"}
    out = []
    for name in sorted(os.listdir(folder)):
        p = os.path.join(folder, name, "results.json")
        if os.path.isfile(p):
            with open(p) as f:
                d = json.load(f)
            for when, key in (("prepared", "mex_versions"), ("checked", "versions")):
                made = {k: (d.get(key) or {}).get(k) for k in now}
                if made != now:
                    pytest.fail(
                        f"{CROSS_DIR}: {name} was {when} with {made}, these tests run with "
                        f"{now}: make it again (cross_driver.py)",
                        pytrace=False,
                    )
            out += [dict(r, run=name) for r in d["records"]]
    if not out:
        pytest.fail(f"{CROSS_DIR}={folder} holds no <run>/results.json", pytrace=False)
    return out


@pytest.fixture(scope="module")
def records(tmp_path_factory) -> list[dict]:
    """every check of the matrix: from the golden store's MATLAB side (rebuilt and checked
    here) and from the folders PETAKIT5D_IO1_CROSS_DIR names"""
    out = _folder_records()
    if oracle.Store.from_env() is not None:
        out += _store_records(tmp_path_factory.mktemp("io_cross") / "m")
    if not out:
        pytest.skip(f"{NO_STORE}; {CROSS_DIR} (finished matrix folders) is not set either")
    return out


def _known(r):
    return next(
        (why for chk, pat, why in KNOWN if chk == r["check"] and re.search(pat, r["case"])), None
    )


def test_every_check_passes_or_is_a_known_gap(records):
    bad = [r for r in records if r["status"] in ("fail", "error") and not _known(r)]
    assert not bad, "\n".join(
        f"{r['run']} {r['side']} {r['case']} {r['check']}: {r['status']} {r['detail']}"
        for r in bad[:40]
    )


def test_tiff_files_and_zarr_chunks_are_byte_identical_to_the_mex(records):
    # tiff: the bytes where the mex's cpp-tiff is the packages' (a known gap otherwise), and
    # the tags and voxels always
    for chk in (
        "bytes_py_eq_mex",
        "bytes_py1_eq_mex1",
        "content_py_eq_mex",
        "content_py1_eq_mex1",
        "strips_py_eq_mex",
        "strips_py1_eq_mex1",
        "bytes_pydirect_eq_py",
        "chunk_bytes_py_eq_mex",
        "zarray_py_eq_mex",
    ):
        rs = [r for r in records if r["check"] == chk]
        assert rs, chk
        assert all(r["status"] in ("pass", "n/a") or _known(r) for r in rs), chk


def test_known_gaps_still_show(records):
    # a gap that no longer shows was fixed upstream: update KNOWN and the report
    for chk, pat, why in KNOWN:
        hits = [r for r in records if r["check"] == chk and re.search(pat, r["case"])]
        if any(r["status"] != "n/a" for r in hits):  # n/a: zarr-python is not installed
            assert any(r["status"] in ("fail", "error") for r in hits), (
                f"{chk} {pat} passes now: {why}"
            )


def test_third_party_readers_ran(records):
    """tifffile and zarr-python read every file (n/a where they are missing here: a skip)"""
    na = [
        r
        for r in records
        if r["status"] == "n/a" and r["check"].startswith(("tifffile_", "zarr_python_"))
    ]
    if na:
        why = sorted({r["detail"].split(":")[0] for r in na})
        pytest.skip(f"{len(na)} reads by tifffile or zarr-python not run: {'; '.join(why)}")


def test_strip_check_sees_tags_and_bytes_but_not_offsets(tmp_path):
    import cross_driver
    import numpy as np
    import tifffile

    a = np.arange(6 * 7 * 2, dtype=np.uint16).reshape(2, 6, 7)
    kw = {"rowsperstrip": 3, "metadata": None}
    tifffile.imwrite(tmp_path / "a.tif", a, align=16, **kw)
    tifffile.imwrite(tmp_path / "moved.tif", a, align=4096, **kw)  # only the offsets differ
    tifffile.imwrite(tmp_path / "rows.tif", a, align=16, rowsperstrip=2, metadata=None)
    tifffile.imwrite(tmp_path / "data.tif", a + 1, align=16, **kw)
    with tifffile.TiffFile(tmp_path / "a.tif") as t, tifffile.TiffFile(tmp_path / "moved.tif") as u:
        assert t.pages[0].dataoffsets != u.pages[0].dataoffsets
    assert cross_driver._tiff_strips_equal(tmp_path / "a.tif", tmp_path / "moved.tif") is True
    ok, why = cross_driver._tiff_strips_equal(tmp_path / "a.tif", tmp_path / "rows.tif")
    assert not ok and "tags" in why
    ok, why = cross_driver._tiff_strips_equal(tmp_path / "a.tif", tmp_path / "data.tif")
    assert ok is False and "strip bytes" in why
