"""The PSF of a decon task that starts without the decon wrapper's generated PSF file
(``decon.rl_file.make_task_psf``; parity row DC1 of ``docs/parity/decon.md``).

XR_decon_data_wrapper generates each PSF once at the data's z step ``dz``
(``psf_gen_new(psf, dzPSF, dz)``, cropped to its support for methods other than OMW) and writes
it as ``<result folder>/psfgen/<psf>_<method>.tif``, which the RLdecon of its tasks reads
(XR_RLdeconFrame3D, the in-memory batches, the in-place blocks). In MATLAB a task that starts
without that file (a job run alone, or after the file was removed) generates its own at RLdecon's
z step ``dz sind(angle)``, and an OMW back projector from it: other filters, other voxels. The
port's tasks make the wrapper's file instead; ``matlab_quirks`` gives MATLAB's.

Oracle cases:

- ``wrapper.*``: MATLAB's XR_decon_data_wrapper (which makes the PSF file before its tasks)
  against the port's wrapper whose tasks start without it (the wrapper's PSF step left out): the
  same files, for RL with a resampled PSF, OMW with ``skewed`` true and false, deconRotate, and
  the in-place (RL; OMW with ``skewed`` true and false) and in-memory large-file methods;
- ``wrapper_case.*``: whole wrapper runs with a method name not in lower case ('OMW',
  'Simplified'), the port in its default mode: MATLAB's tasks never find the wrapper's file then
  and make their own PSF, and the port's keep that;
- ``lone_block.*``: MATLAB's RLdecon_for_zarr_block alone without the file (RL, OMW with
  ``skewed`` true and false) against the port's block with ``matlab_quirks``: MATLAB's PSF at
  ``dz sind(angle)`` and the back projector made from it.

Each runs on both CPU FFT backends (``.exact``: MATLAB's bits; ``.permissive``: decision record
0006).

The pytest functions: the port's lone tasks (the block, the frame task, the large-file
functions) make the wrapper's filter files and its results bit for bit; ``matlab_quirks`` makes
RLdecon's own; ``make_task_psf``'s rules; no file where RLdecon skips or refuses the call; an
all-zero PSF and a method name in another case as MATLAB's lone task.
"""

from __future__ import annotations

import math
import os
import warnings

import numpy as np
import pytest

from petakit5d import fft as P
from petakit5d.decon import dataset as D
from petakit5d.decon import rl
from petakit5d.testing import oracle
from petakit5d.testing.cases import Case, InPath, Tree
from petakit5d.testing.compare import Masks, compare_trees, scan_tree, tol, tree
from petakit5d.testing.fft_reference import digests_hold_here
from petakit5d.testing.synth import CounterRNG, beads, decon_psf, write_tiff, write_zarr_matlab

BACKENDS = ("exact", "permissive")
XY, DZ, DZ_PSF, BG = 0.108, 0.2, 0.1, 100
IM = (32, 48, 44)  # (z, y, x): MATLAB's 48 x 44 x 32
BLUR = (math.sqrt(0.8**2 + 2.0**2), math.sqrt(0.8**2 + 1.5**2))  # (z, yx)
FSN = (
    "Scan_Iter_0000_0000_CamA_ch0_CAM1_stack0000_488nm_0000000msec_0000000000msecAbs_"
    "000x_000y_000z_0000t"
)

PERMISSIVE_U16 = tol(
    reason="0006: uint16 deconvolution with the permissive FFT backend (at most 1 count in at "
    "most 0.1% of the voxels)",
    abs=1,
    max_frac=1e-3,
)
PERMISSIVE_TOL = tol(
    reason="0006: deconvolution with the permissive FFT backend (relative L2 <= 1e-4)", rel_l2=1e-4
)
PERMISSIVE_BP = tol(
    reason="accepted (R02, 2026-11-13): the back projector and its masked Wiener filter with the "
    "permissive backend: max <= 1e-5 of the largest value, relative L2 <= 1e-5 (masks identical)",
    rel_max=1e-5,
    rel_l2=1e-5,
)
PERMISSIVE_FFT = tol(
    reason="0006: FFT-based outputs with the permissive FFT backend, single precision (max <= "
    "1e-5 of the largest value, relative L2 <= 1e-6)",
    rel_max=1e-5,
    rel_l2=1e-6,
)
# (R02: MATLAB also saves a figure of the back projector, which the port does not draw)
FIGURE = r".*_figure\.png$"


# ---------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------


def frame(seed: int, shape=IM) -> np.ndarray:
    """blurred beads on a background of 100 (uint16, (z, y, x))"""
    rng = CounterRNG(seed, "task_psf_frame")
    nz, ny, nx = shape
    u = rng.uniform((8, 3))
    pos = np.column_stack(
        [2 + (nz - 4) * u[:, 0], 6 + (ny - 12) * u[:, 1], 6 + (nx - 12) * u[:, 2]]
    )
    im = beads(shape, pos, BLUR, 1000.0, float(BG))
    return np.floor(im + np.float32(0.5)).astype(np.uint16)


def psf_raw() -> np.ndarray:
    """a Gaussian PSF of 31^3 with 5% deterministic noise (no exactly tied |OTF| values at the
    OMW mask's threshold)"""
    p = decon_psf((31, 31, 31), (2.0, 1.5))
    u = CounterRNG(21, "psf_noise").uniform(p.shape, np.float32)
    p = p * (np.float32(1) + np.float32(0.05) * u)
    return np.floor(p + np.float32(0.5)).astype(np.uint16)


def make_root(*, zarr=False):
    """data/<FSN>.tif (or a MATLAB-layout .zarr with 16^3 chunks) and psf/PSF_CamA.tif"""

    def make(folder):
        folder = os.fspath(folder)
        os.makedirs(os.path.join(folder, "data"))
        os.makedirs(os.path.join(folder, "psf"))
        write_tiff(os.path.join(folder, "psf", "PSF_CamA.tif"), psf_raw())
        im = frame(1)
        if zarr:
            write_zarr_matlab(
                os.path.join(folder, "data", FSN + ".zarr"), im.transpose(1, 2, 0), (16, 16, 16)
            )
        else:
            write_tiff(os.path.join(folder, "data", FSN + ".tif"), im)

    return make


def files_tree(single=False):
    return tree(
        ignore=[FIGURE],
        per_file={
            "*_back_projector_*": PERMISSIVE_BP,
            "*_OTF.tif": PERMISSIVE_FFT,
            "*/psfgen/*": PERMISSIVE_FFT,
            "*_info.mat": PERMISSIVE_TOL,
            "*": PERMISSIVE_TOL if single else PERMISSIVE_U16,
        },
        tiff_bytes=False,
    )


# ---------------------------------------------------------------------------------------------
# wrapper.*: MATLAB's wrapper against the port's wrapper whose tasks make the PSF file
# ---------------------------------------------------------------------------------------------

# in{1}: the root; in{2}: the dataset folder under it; then the parameters, with the PSFs
# relative to the root
_WRAPPER_CODE = (
    "d = in{1}; p = [d, in{2}]; a = in(3 : end); "
    "for i = find(cellfun(@(x) ischar(x) && strcmpi(x, 'psfFullpaths'), a)), "
    "a{i + 1} = cellfun(@(x) [d, x], a{i + 1}, 'UniformOutput', false); end; "
    "XR_decon_data_wrapper(p, a{:}); out = {};"
)


def _without_wrapper_psfs(lone: bool):
    """the port's wrapper with its PSF step (checks only, no psfgen file) when ``lone``: its
    tasks then start without the generated PSF (checked), and one of them makes it (checked
    after the run)"""
    import contextlib

    from petakit5d.core.paths import fileparts

    @contextlib.contextmanager
    def ctx():
        if not lone:
            yield
            return
        orig = D._generate_psfs
        made = []

        def checks_only(psfs, paths, decon_name, method, dz_psf, dz, psf_gen, uuid):
            orig(psfs, paths, decon_name, method, dz_psf, dz, False, uuid)
            for fn in psfs:
                for path in paths:
                    final = f"{path}/{decon_name}/psfgen/{fileparts(fn)[1]}_{method}.tif"
                    assert not os.path.exists(final), "the wrapper made its PSF file"
                    made.append(final)

        D._generate_psfs = checks_only
        try:
            yield
        finally:
            D._generate_psfs = orig
        assert made, "the wrapper's PSF step did not run"
        for final in made:
            assert os.path.isfile(final), "no task made the wrapper's PSF file"

    return ctx()


def run_wrapper(d, data, *opts, backend, lone=True):
    """the port's wrapper (MATLAB names), its tasks without the generated PSF if ``lone``"""
    from petakit5d import matlab

    a = list(opts)
    for i, v in enumerate(opts):
        if isinstance(v, str) and v.lower() == "psffullpaths":
            a[i + 1] = [d + x for x in a[i + 1]]
    rl.clear_otf_cache()
    with _without_wrapper_psfs(lone), P.using(backend), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        matlab.XR_decon_data_wrapper(d + data, *a)
    return []


WRAPPER_BASE = [
    "channelPatterns",
    ["CamA_ch0"],
    "psfFullpaths",
    ["psf/PSF_CamA.tif"],
    "xyPixelSize",
    XY,
    "dz",
    DZ,
    "dzPSF",
    DZ_PSF,
    "background",
    BG,
    "edgeErosion",
    0,
    "save16bit",
    True,
    "parseCluster",
    False,
    "GPUJob",
    False,
    "deconIter",
    2,
]
_OMW = ["RLMethod", "omw", "wienerAlpha", 0.005, "OTFCumThresh", 0.9]
_IN_PLACE = [
    "zarrFile",
    True,
    "largeFile",
    True,
    "largeMethod",
    "inplace",
    "batchSize",
    [32, 32, 16],
    "blockSize",
    [16, 16, 8],
]
_IN_MEMORY = ["largeFile", True, "largeMethod", "inmemory", "batchSize", [32, 32, 16]]
_TIF = make_root()
_ZARR = make_root(zarr=True)

# (variant, options, root)
WRAPPER_VARIANTS = [
    ("rl", [], _TIF),
    ("omw.skewed_false", [*_OMW, "skewed", False], _TIF),
    ("omw.skewed_true", [*_OMW, "skewed", True], _TIF),
    ("decon_rotate", ["deconRotate", True], _TIF),
    ("inplace.rl", _IN_PLACE, _ZARR),
    ("inplace.omw.skewed_false", [*_IN_PLACE, *_OMW, "skewed", False], _ZARR),
    ("inplace.omw.skewed_true", [*_IN_PLACE, *_OMW, "skewed", True], _ZARR),
    ("inmemory.rl", _IN_MEMORY, _TIF),
]

CASES: list[Case] = []
for _v, _opts, _root in WRAPPER_VARIANTS:
    for _be in BACKENDS:
        CASES.append(
            Case(
                f"wrapper.{_v}.{_be}",
                code=_WRAPPER_CODE,
                args=[InPath("root"), "data/", *WRAPPER_BASE, *_opts],
                nargout=0,
                python=run_wrapper,
                py_kwargs={"backend": _be},
                inputs={"root": Tree(_root, "root")},
                tree=files_tree() if _be == "permissive" else tree(ignore=[FIGURE]),
            )
        )


# whole wrapper runs with a method name given in another case: MATLAB's tasks look for the
# lower-case name, never find the wrapper's file on a case-sensitive file system and make their
# own PSF; the port's keep that (DC1)
CASE_VARIANTS = [
    ("omw_upper", ["RLMethod", "OMW", "wienerAlpha", 0.005, "OTFCumThresh", 0.9, "skewed", False]),
    ("simplified_capital", ["RLMethod", "Simplified"]),
]
for _v, _opts in CASE_VARIANTS:
    for _be in BACKENDS:
        CASES.append(
            Case(
                f"wrapper_case.{_v}.{_be}",
                code=_WRAPPER_CODE,
                args=[InPath("root"), "data/", *WRAPPER_BASE, *_opts],
                nargout=0,
                python=run_wrapper,
                py_kwargs={"backend": _be, "lone": False},
                inputs={"root": Tree(_TIF, "root")},
                tree=files_tree() if _be == "permissive" else tree(ignore=[FIGURE]),
            )
        )


# ---------------------------------------------------------------------------------------------
# lone_block.*: MATLAB's block alone against the port's with matlab_quirks
# ---------------------------------------------------------------------------------------------

# the whole volume as one batch of a result with chunks of 16 x 16 x 8 (MATLAB's [y x z])
_BLOCK_CODE = (
    "d = in{1}; a = in(5 : end); outFn = [d, 'decon/out.zarr']; mkdir([d, 'decon/flags']); "
    "createzarr(outFn, dataSize=[48, 44, 32], blockSize=[16, 16, 8], dtype='uint16'); "
    "RLdecon_for_zarr_block(1, [d, 'data/', in{2}], [d, 'psf/PSF_CamA.tif'], outFn, "
    "[d, 'decon/flags/blocks_1_1.mat'], [1, 1, 1, 48, 44, 32], [1, 1, 1, 48, 44, 32], "
    "in{3}, in{4}, a{:}); out = {};"
)
BLOCK_BASE = ["Background", BG, "dzPSF", DZ_PSF, "DeconIter", 2, "psfGen", True]


def run_block(d, frame_fn, xy, dz, *opts, backend, quirks=True, decon="decon/"):
    """the block task alone on the whole volume (MATLAB names)"""
    from petakit5d import matlab
    from petakit5d.io import create_zarr

    out_fn = d + decon + "out.zarr"
    os.makedirs(d + decon + "flags", exist_ok=True)
    create_zarr(out_fn, data_size=IM, block_size=(8, 16, 16), dtype="uint16")
    rl.clear_otf_cache()
    box = [1, 1, 1, 48, 44, 32]
    with P.using(backend), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        matlab.RLdecon_for_zarr_block(
            1,
            d + "data/" + frame_fn,
            d + "psf/PSF_CamA.tif",
            out_fn,
            d + decon + "flags/blocks_1_1.mat",
            box,
            box,
            xy,
            dz,
            *opts,
            matlab_quirks=quirks,
        )
    return []


BLOCK_VARIANTS = [
    ("rl", ["RLMethod", "simplified"]),
    ("omw.skewed_false", [*_OMW, "skewed", False]),
    ("omw.skewed_true", [*_OMW, "skewed", True]),
]
for _v, _opts in BLOCK_VARIANTS:
    for _be in BACKENDS:
        CASES.append(
            Case(
                f"lone_block.{_v}.quirks.{_be}",
                code=_BLOCK_CODE,
                args=[InPath("root"), FSN + ".zarr", XY, DZ, *BLOCK_BASE, *_opts],
                nargout=0,
                python=run_block,
                py_kwargs={"backend": _be},
                inputs={"root": Tree(_ZARR, "root")},
                tree=files_tree() if _be == "permissive" else tree(ignore=[FIGURE]),
            )
        )


def case_insensitive(folder) -> bool:
    """whether the file system of ``folder`` takes a name in another case for the same file
    (macOS' and Windows' defaults): a file written and looked up in another case"""
    probe = os.path.join(os.fspath(folder), "CaseProbe_y.tmp")
    with open(probe, "w"):
        pass
    try:
        return os.path.exists(os.path.join(os.fspath(folder), "caseprobe_Y.tmp"))
    finally:
        os.remove(probe)


def _check(case, tmp_path):
    if case.id.startswith("wrapper_case.") and case_insensitive(tmp_path):
        pytest.skip(
            "MATLAB's reference holds on a case-sensitive file system: on a case-insensitive one "
            "the tasks find the wrapper's file under the other case (decon.md DC1; "
            "test_a_method_in_another_case_finds_the_wrappers_file_on_a_case_insensitive_fs)"
        )
    if ".exact" in case.id:
        reason = digests_hold_here()
        if reason:
            pytest.skip(reason)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        oracle.check(case, tmp_path)


@oracle.parametrize(CASES)
def test_matlab(case, tmp_path):
    _check(case, tmp_path)


# ---------------------------------------------------------------------------------------------
# the port's lone tasks against its wrapper's files
# ---------------------------------------------------------------------------------------------


def _root(tmp_path, name, zarr=False) -> str:
    folder = tmp_path / name
    make_root(zarr=zarr)(folder)
    return str(folder) + "/"


def _files_report(a: str, b: str, root_a: str, root_b: str, ignore=()):
    """the comparison of the files under a and b, each side's own root folder masked in every
    form a path takes in its files (the parameter files hold the folders: forward slashes,
    backslashes, and backslashes escaped in JSON text; ``Masks.with_paths``)"""
    return compare_trees(
        scan_tree(a),
        scan_tree(b),
        tree(ignore=[FIGURE, *ignore]),
        ref_masks=Masks().with_paths(root=root_a),
        act_masks=Masks().with_paths(root=root_b),
    )


def _same_files(root_a: str, root_b: str, rel: str, ignore=()) -> None:
    """the files under <root>/<rel> of the two roots: the same names and, bit for bit, the same
    contents (voxels, .mat variables but the times, text)"""
    rep = _files_report(root_a + rel, root_b + rel, root_a, root_b, ignore)
    assert rep.ok, str(rep)


def _wrapper_psfs(d: str, method: str, decon: str = "decon") -> None:
    """the wrapper's PSF step (decon_dataset's) into <d>/<decon>/psfgen/"""
    os.makedirs(f"{d}{decon}/psfgen", exist_ok=True)
    D._generate_psfs([d + "psf/PSF_CamA.tif"], [d[:-1]], decon, method, DZ_PSF, DZ, True, "u0")


@pytest.mark.parametrize("variant", BLOCK_VARIANTS, ids=[v[0] for v in BLOCK_VARIANTS])
def test_lone_block_makes_the_wrappers_filters(tmp_path, variant):
    """a block task without the wrapper's generated PSF makes it as the wrapper does, and its
    back projector, OTF and mask and its result are those of the block with the wrapper's files
    (RL; OMW with skewed true and false): a block task replayed alone"""
    _, opts = variant
    method = opts[1]
    d1, d2, d3 = (_root(tmp_path, n, zarr=True) for n in ("wrapper", "lone", "quirks"))
    _wrapper_psfs(d1, method)
    for d, quirks in ((d1, False), (d2, False), (d3, True)):
        run_block(d, FSN + ".zarr", XY, DZ, *BLOCK_BASE, *opts, backend="permissive", quirks=quirks)
    assert os.path.isfile(f"{d2}decon/psfgen/PSF_CamA_{method}.tif")
    _same_files(d1, d2, "decon")
    # (MATLAB's lone block: RLdecon's own PSF at dz sind(angle), not the wrapper's)
    rep = compare_trees(scan_tree(d1 + "decon"), scan_tree(d3 + "decon"), tree(ignore=[FIGURE]))
    assert not rep.ok


@pytest.mark.parametrize("variant", WRAPPER_VARIANTS, ids=[v[0] for v in WRAPPER_VARIANTS])
def test_lone_tasks_match_the_wrapper_run(tmp_path, variant):
    """the wrapper's tasks started without its generated PSF (the frame task, its in-place
    controller and blocks, its in-memory batches) write what the wrapper's run writes, bit for
    bit: RL, OMW with skewed true and false, deconRotate, in-place RL and OMW, in-memory"""
    _, opts, root = variant
    roots = []
    for name, lone in (("wrapper", False), ("lone", True)):
        folder = tmp_path / name
        root(folder)
        d = str(folder) + "/"
        run_wrapper(d, "data/", *WRAPPER_BASE, *opts, "uuid", "u0", backend="permissive", lone=lone)
        roots.append(d)
    _same_files(*roots, "data/matlab_decon")


def test_lone_tasks_use_the_wrappers_z_step():
    """the wrapper's PSF (and so a lone task's) is resampled to dz, whatever skewed, deskew and
    rotation; RLdecon's own (MATLAB's lone tasks) to dz sind(32.45): fewer planes at dz"""
    from petakit5d.decon import psf as Pf
    from petakit5d.decon.rl_file import wrapper_psf
    from petakit5d.matlabcompat.elementary import sind

    raw = psf_raw()
    w = wrapper_psf(raw, DZ_PSF, DZ, "omw")
    assert np.array_equal(w, Pf.generate_psf(raw.astype(np.float32), DZ_PSF, DZ, 1.5, "masked"))
    own = Pf.generate_psf(raw.astype(np.float32), DZ_PSF, DZ * float(sind(32.45)), 1.5, "masked")
    assert w.shape[0] < own.shape[0]
    assert wrapper_psf(raw, DZ_PSF, DZ, "simplified").shape[0] <= w.shape[0]


def test_task_psf_is_not_replaced_and_needs_a_tiff(tmp_path):
    """make_task_psf writes the wrapper's PSF once (another writer's file is kept), only for a
    tiff PSF and a result folder"""
    from petakit5d.decon.rl_file import make_task_psf, wrapper_psf
    from petakit5d.io import read_tiff

    d = _root(tmp_path, "r")
    psf_fn = d + "psf/PSF_CamA.tif"
    dec = d + "decon"
    assert make_task_psf(psf_fn, dec, "omw", DZ_PSF, DZ)
    fn = f"{dec}/psfgen/PSF_CamA_omw.tif"
    assert np.array_equal(read_tiff(fn), wrapper_psf(psf_raw(), DZ_PSF, DZ, "omw"))
    assert sorted(os.listdir(f"{dec}/psfgen")) == ["PSF_CamA_omw.tif"]
    st = os.stat(fn)
    assert not make_task_psf(psf_fn, dec, "omw", DZ_PSF, 0.5)
    assert os.stat(fn).st_mtime_ns == st.st_mtime_ns
    assert not make_task_psf(d + "psf/PSF_CamA.mat", dec, "simplified", DZ_PSF, DZ)
    assert not make_task_psf(psf_fn, "", "simplified", DZ_PSF, DZ)
    assert not make_task_psf(None, dec, "simplified", DZ_PSF, DZ)
    assert not os.path.exists(f"{dec}/psfgen/PSF_CamA_simplified.tif")


def test_quirks_keep_matlabs_lone_frame_task(tmp_path):
    """XR_RLdeconFrame3D without the wrapper's file: the port's writes the wrapper's PSF file;
    with matlab_quirks RLdecon's own (at dz sind(angle)), as MATLAB's"""
    from petakit5d import matlab
    from petakit5d.decon.rl_file import wrapper_psf
    from petakit5d.io import read_tiff

    shapes = {}
    for name, quirks in (("port", False), ("quirks", True)):
        d = _root(tmp_path, name)
        rl.clear_otf_cache()
        with P.using("permissive"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            matlab.XR_RLdeconFrame3D(
                d + "data/" + FSN + ".tif", XY, DZ, "", "PSFfile", d + "psf/PSF_CamA.tif",
                "dzPSF", DZ_PSF, "Background", BG, "EdgeErosion", 0, "parseCluster", False,
                "DeconIter", 2, matlab_quirks=quirks,
            )  # fmt: skip
        shapes[name] = read_tiff(d + "data/matlab_decon/psfgen/PSF_CamA_simplified.tif")
    assert np.array_equal(shapes["port"], wrapper_psf(psf_raw(), DZ_PSF, DZ, "simplified"))
    assert shapes["quirks"].shape[0] > shapes["port"].shape[0]


def test_task_psf_is_made_once_and_a_lost_race_leaves_nothing(tmp_path, monkeypatch):
    """a file that is there is not generated again; a writer that loses the rename to another
    removes its temporary file"""
    from petakit5d.decon import rl_file as F
    from petakit5d.jobs import publish

    d = _root(tmp_path, "r")
    psf_fn = d + "psf/PSF_CamA.tif"
    assert F.make_task_psf(psf_fn, d + "a", "omw", DZ_PSF, DZ)

    def fail(*a, **k):
        raise AssertionError("generated again")

    with monkeypatch.context() as m:
        m.setattr(F, "wrapper_psf", fail)
        assert not F.make_task_psf(psf_fn, d + "a", "omw", DZ_PSF, DZ)
    monkeypatch.setattr(publish, "rename_no_replace", lambda src, dst: False)
    assert not F.make_task_psf(psf_fn, d + "b", "omw", DZ_PSF, DZ)
    assert os.listdir(d + "b/psfgen") == []


def test_wrapper_psf_is_cropped_except_for_omw():
    """the wrapper's PSF is cropped to its support for methods other than 'omw' (a PSF with an
    empty margin, not resampled: the resampling's ringing fills the margin), as decon_dataset
    writes it"""
    from petakit5d.decon import psf as Pf
    from petakit5d.decon.rl_file import wrapper_psf

    raw = np.zeros((31, 45, 41), np.uint16)
    raw[:, 7:38, 5:36] = psf_raw()
    omw = wrapper_psf(raw, DZ_PSF, DZ_PSF, "omw")
    rlp = wrapper_psf(raw, DZ_PSF, DZ_PSF, "simplified")
    assert np.array_equal(rlp, Pf.crop_psf_support(omw))
    assert rlp.shape[1:] != omw.shape[1:]


@pytest.mark.parametrize("rl_method", ["simplified", "Simplified"])
@pytest.mark.parametrize("method", ["inmemory", "inplace"])
def test_frame_task_passes_quirks_to_the_large_file_functions(tmp_path, method, rl_method):
    """XR_RLdeconFrame3D's large-file paths without the wrapper's file: the port's make it;
    with matlab_quirks (MATLAB's batches and blocks generate their own) they don't, nor for a
    method name not in lower case (MATLAB's never find the wrapper's file then)"""
    from petakit5d import matlab

    made = {}
    for name, quirks in (("port", False), ("quirks", True)):
        d = _root(tmp_path, name, zarr=method == "inplace")
        rl.clear_otf_cache()
        ext = ".zarr" if method == "inplace" else ".tif"
        with P.using("permissive"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            matlab.XR_RLdeconFrame3D(
                d + "data/" + FSN + ext, XY, DZ, d + "decon", "PSFfile", d + "psf/PSF_CamA.tif",
                "dzPSF", DZ_PSF, "Background", BG, "EdgeErosion", 0, "parseCluster", False,
                "DeconIter", 1, "largeFile", True, "largeMethod", method, "batchSize",
                [32, 32, 16], "blockSize", [16, 16, 8], "saveZarr", method == "inplace",
                "jobLogDir", d + "logs", "RLMethod", rl_method, matlab_quirks=quirks,
            )  # fmt: skip
        made[name] = os.path.isfile(d + "decon/psfgen/PSF_CamA_simplified.tif")
    assert made == {"port": rl_method == "simplified", "quirks": False}


def _frame(d, *opts, quirks=False, psf="psf/PSF_CamA.tif"):
    """XR_RLdeconFrame3D of the root's frame into data/matlab_decon (MATLAB names)"""
    from petakit5d import matlab

    rl.clear_otf_cache()
    with P.using("permissive"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        matlab.XR_RLdeconFrame3D(
            d + "data/" + FSN + ".tif", XY, DZ, "", "PSFfile", d + psf, "dzPSF", DZ_PSF,
            "Background", BG, "EdgeErosion", 0, "parseCluster", False, "DeconIter", 1, *opts,
            matlab_quirks=quirks,
        )  # fmt: skip


def test_a_skipped_decon_makes_no_psf(tmp_path):
    """RLdecon's skip (every result to save is there: the DSR result of a rotation) comes before
    the task's PSF: no psfgen file, as MATLAB's"""
    d = _root(tmp_path, "r")
    dsr = d + "data/matlab_decon/DSR/"
    os.makedirs(dsr)
    write_tiff(dsr + FSN + ".tif", frame(5))
    _frame(d, "Rotate", True, "save3Dstack", [False, False, True])
    assert not os.path.exists(d + "data/matlab_decon/psfgen/PSF_CamA_simplified.tif")


@pytest.mark.parametrize("method", ["bogus", "OMW"])
def test_a_refused_method_makes_no_psf(tmp_path, method):
    """a method RLdecon refuses (an unknown one; for the block, a name not in lower case) fails
    before the task's PSF is made"""
    from petakit5d.params.spec import MatlabArgumentError

    d = _root(tmp_path, "r", zarr=method == "OMW")
    if method == "bogus":
        with pytest.raises(MatlabArgumentError):
            _frame(d, "RLMethod", method)
        folder = d + "data/matlab_decon/psfgen"
    else:
        with pytest.raises(MatlabArgumentError):
            run_block(d, FSN + ".zarr", XY, DZ, *BLOCK_BASE, "RLMethod", method,
                      backend="permissive", quirks=False)  # fmt: skip
        folder = d + "decon/psfgen"
    assert not os.path.isdir(folder) or os.listdir(folder) == []


def test_an_all_zero_psf_goes_on_as_matlabs_lone_task(tmp_path):
    """a PSF the generation fails on (all zero): the task's PSF can't be made, and RLdecon's own
    path prints the error and goes on with the raw PSF, as MATLAB's lone task (quirks)"""
    roots = []
    for name, quirks in (("wrapper", True), ("lone", False)):
        d = _root(tmp_path, name)
        write_tiff(d + "psf/PSF_zero.tif", np.zeros((31, 31, 31), np.uint16))
        _frame(d, psf="psf/PSF_zero.tif", quirks=quirks)
        roots.append(d)
    assert os.path.isfile(roots[1] + "data/matlab_decon/" + FSN + ".tif")
    assert not os.path.exists(roots[1] + "data/matlab_decon/psfgen/PSF_zero_simplified.tif")
    _same_files(*roots, "data/matlab_decon")


def test_a_failed_write_leaves_no_temporary_file(tmp_path, monkeypatch):
    """the temporary file of a write that fails is removed"""
    from petakit5d import io
    from petakit5d.decon.rl_file import make_task_psf

    d = _root(tmp_path, "r")
    real = io.write_tiff

    def broken(data, path, **kw):
        real(data, path, **kw)
        raise OSError("disk full")

    monkeypatch.setattr(io, "write_tiff", broken)
    with pytest.raises(OSError):
        make_task_psf(d + "psf/PSF_CamA.tif", d + "decon", "omw", DZ_PSF, DZ)
    assert os.listdir(d + "decon/psfgen") == []


def test_a_method_in_another_case_keeps_matlabs_psf(tmp_path):
    """XR_RLdeconFrame3D lowers the method name, so with 'Simplified' its RLdecon never finds the
    wrapper's file: the port's task then makes RLdecon's own PSF, as MATLAB's (DC1)"""
    files = {}
    for name, quirks in (("wrapper", True), ("lone", False)):
        d = _root(tmp_path, name)
        _frame(d, "RLMethod", "Simplified", quirks=quirks)
        files[name] = d
    _same_files(files["wrapper"], files["lone"], "data/matlab_decon")


def _flaky_write(monkeypatch):
    """io.write_tiff that fails once (the task's PSF), then writes"""
    from petakit5d import io

    real, calls = io.write_tiff, []

    def flaky(data, path, **kw):
        calls.append(path)
        if len(calls) == 1:
            raise OSError(28, "No space left on device")
        return real(data, path, **kw)

    monkeypatch.setattr(io, "write_tiff", flaky)


def test_a_failed_write_of_the_task_psf_raises(tmp_path, monkeypatch):
    """the task's PSF can't be written: the task fails (no decon with RLdecon's own PSF, no other
    PSF left under the wrapper's name), and a later run makes the wrapper's"""
    from petakit5d.decon.rl_file import wrapper_psf
    from petakit5d.io import read_tiff

    d = _root(tmp_path, "r")
    with monkeypatch.context() as m:
        _flaky_write(m)
        with pytest.raises(OSError):
            _frame(d)
    folder = d + "data/matlab_decon/"
    assert os.listdir(folder + "psfgen") == []
    assert not os.path.exists(folder + FSN + ".tif")
    _frame(d)
    psf = read_tiff(folder + "psfgen/PSF_CamA_simplified.tif")
    assert np.array_equal(psf, wrapper_psf(psf_raw(), DZ_PSF, DZ, "simplified"))


@pytest.mark.skipif(
    os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs a folder its owner cannot write (POSIX, not root)",
)
def test_a_read_only_psfgen_folder_raises(tmp_path):
    """a psfgen folder the task can't write: the task fails instead of deconvolving silently"""
    import stat

    d = _root(tmp_path, "r")
    folder = d + "data/matlab_decon/psfgen"
    os.makedirs(folder)
    os.chmod(folder, stat.S_IRUSR | stat.S_IXUSR)
    try:
        # (the TIFF writer's error: RuntimeError from the bindings, OSError from the file system)
        with pytest.raises((OSError, RuntimeError)):
            _frame(d)
    finally:
        os.chmod(folder, stat.S_IRWXU)
    assert os.listdir(folder) == []
    assert not os.path.exists(d + "data/matlab_decon/" + FSN + ".tif")


def test_the_case_probe(tmp_path, monkeypatch):
    """case_insensitive leaves no file behind and answers what a lookup in another case finds
    (a case-insensitive file system simulated by a lookup that folds the case)"""
    import sys

    if sys.platform.startswith("linux"):
        assert not case_insensitive(tmp_path)
    assert os.listdir(tmp_path) == []
    real = os.path.exists

    def folding(p):
        folder, name = os.path.split(os.fspath(p))
        return real(p) or any(n.lower() == name.lower() for n in os.listdir(folder or "."))

    monkeypatch.setattr(os.path, "exists", folding)
    assert case_insensitive(tmp_path)
    assert os.listdir(tmp_path) == []


def test_a_method_in_another_case_finds_the_wrappers_file_on_a_case_insensitive_fs(tmp_path):
    """the wrapper with 'OMW' writes psfgen/PSF_CamA_OMW.tif (cropped: its crop test is
    case-sensitive), the task looks for PSF_CamA_omw.tif: on a case-insensitive file system
    (macOS, Windows; simulated here by a second name for the wrapper's file) that is the
    wrapper's file, and the port's task deconvolves with it, as MATLAB's would; on a
    case-sensitive one it makes RLdecon's own PSF (the wrapper_case.* cases)"""
    import contextlib

    from petakit5d.io import read_tiff

    @contextlib.contextmanager
    def other_case_name():
        orig = D._generate_psfs

        def gen(psfs, paths, decon_name, method, dz_psf, dz, psf_gen, uuid):
            orig(psfs, paths, decon_name, method, dz_psf, dz, psf_gen, uuid)
            folder = f"{paths[0]}/{decon_name}/psfgen/"
            if not case_insensitive(folder):
                os.link(
                    folder + f"PSF_CamA_{method}.tif", folder + f"PSF_CamA_{method.lower()}.tif"
                )

        D._generate_psfs = gen
        try:
            yield
        finally:
            D._generate_psfs = orig

    opts = ["RLMethod", "OMW", "wienerAlpha", 0.005, "OTFCumThresh", 0.9, "skewed", False]
    planes = {}
    for name, insensitive in (("insensitive", True), ("sensitive", False)):
        d = _root(tmp_path, name)
        ctx = other_case_name() if insensitive else contextlib.nullcontext()
        with ctx:
            run_wrapper(d, "data/", *WRAPPER_BASE, *opts, backend="permissive", lone=False)
        g = d + "data/matlab_decon/psfgen/"
        bp = read_tiff(g + "PSF_CamA_back_projector_alpha_0.005000_otf_cum_thresh_0.900000.tif")
        planes[name] = (read_tiff(g + "PSF_CamA_OMW.tif").shape[0], bp.shape[0])
    # (the wrapper's PSF: 16 planes; RLdecon's own: 29)
    assert planes["insensitive"][1] == planes["insensitive"][0] == 16
    if not case_insensitive(tmp_path):
        assert planes["sensitive"] == (16, 29)


def test_root_masks_cover_windows_paths(tmp_path):
    """the comparison masks each side's own root in every form its files hold it: forward
    slashes, backslashes, and backslashes escaped in JSON text (as on Windows, where a root of
    backslashes gets '/data/' appended); a difference elsewhere, or another folder, still shows"""
    import json

    ra, rb = "C:\\Users\\runner\\T\\wrapper", "C:\\Users\\runner\\T\\lone"

    def params(folder, root, x=1, rel="/data/"):
        os.makedirs(folder, exist_ok=True)
        pr = {"dataPaths": root + rel, "fwd": root.replace("\\", "/") + "/psf/a.tif", "x": x}
        with open(os.path.join(folder, "parameters.json"), "w") as f:
            json.dump(pr, f, indent=2)

    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    params(a, ra)
    params(b, rb)
    assert "\\\\wrapper/data/" in open(os.path.join(a, "parameters.json")).read()
    assert _files_report(a, b, ra, rb).ok
    assert not compare_trees(scan_tree(a), scan_tree(b), tree()).ok
    params(b, rb, x=2)
    assert not _files_report(a, b, ra, rb).ok
    params(b, rb.replace("lone", "other"))
    assert not _files_report(a, b, ra, rb).ok
