"""The PSF of a decon task that starts without the decon wrapper's generated PSF file
(``decon.rl_file.make_task_psf``; parity row DC1 of ``docs/parity/decon.md``).

XR_decon_data_wrapper generates each PSF once at the data's z step ``dz``
(``psf_gen_new(psf, dzPSF, dz)``, cropped to its support for methods other than OMW) and writes
it as ``<result folder>/psfgen/<psf>_<method>.tif``, which the RLdecon of its tasks reads
(XR_RLdeconFrame3D, the in-memory batches, the in-place blocks). In MATLAB a task that starts
without that file (a job run alone, or after the file was removed) generates its own at RLdecon's
z step ``dz sind(angle)``, and an OMW back projector from it: other filters, other voxels; and
as its tasks look for the lower-case method name, on a case-sensitive file system every task of
a run with a method name not in lower case ('OMW', 'Simplified') does so. The port's tasks read
the wrapper's file under the name as given and make it as the wrapper does if it is missing,
whatever the case and the file system (DC1, option (c), approved 2026-12-03); ``matlab_quirks``
gives MATLAB's (Linux) behaviour.

Oracle cases:

- ``wrapper.*``: MATLAB's XR_decon_data_wrapper (which makes the PSF file before its tasks)
  against the port's wrapper whose tasks start without it (the wrapper's PSF step left out): the
  same files, for RL with a resampled PSF, OMW with ``skewed`` true and false, deconRotate, and
  the in-place (RL; OMW with ``skewed`` true and false) and in-memory large-file methods;
- ``wrapper_case.*``: whole wrapper runs with a method name not in lower case ('OMW',
  'Simplified') on Linux, the port with ``matlab_quirks``: MATLAB's tasks never find the
  wrapper's file then and make their own PSF (skipped on a case-insensitive file system, where
  the lower-case name finds the wrapper's file);
- ``wrapper_case_found.*``: the same runs with the wrapper's file found under the lower-case name
  (MATLAB's run with a copy of the wrapper's file under that name, made by a first wrapper run
  into another folder and removed after the run: what MATLAB does on a case-insensitive file
  system), the port in its default mode, on every file system;
- ``lone_block.*``: MATLAB's RLdecon_for_zarr_block alone without the file (RL, OMW with
  ``skewed`` true and false) against the port's block with ``matlab_quirks``: MATLAB's PSF at
  ``dz sind(angle)`` and the back projector made from it.

Each runs on both CPU FFT backends (``.exact``: MATLAB's bits; ``.permissive``: decision record
0006).

The pytest functions: the port's lone tasks (the block, the frame task, the large-file
functions), also with a method name not in lower case, make the wrapper's filter files and its
results bit for bit; ``matlab_quirks`` makes RLdecon's own; ``make_task_psf``'s rules; no file
where RLdecon skips or refuses the call; an all-zero PSF as MATLAB's lone task; a method name in
another case: the wrapper's PSF by default, on a case-sensitive and a (simulated)
case-insensitive file system alike, MATLAB's with ``matlab_quirks``.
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
from petakit5d.testing.matlab_defaults import matlab_values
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


def files_tree(single=False, masks=(), ignore=(), ignore_fields=()):
    return tree(
        ignore=[FIGURE, *ignore],
        masks=masks,
        ignore_fields=ignore_fields,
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

        def checks_only(psfs, paths, decon_name, method, dz_psf, dz, psf_gen, uuid, **kw):
            orig(psfs, paths, decon_name, method, dz_psf, dz, False, uuid, **kw)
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


def _lower_case_link():
    """a case-insensitive file system, simulated: after the wrapper's PSF step a second,
    lower-case name for its file (where the file system tells the names apart), removed after
    the run, as MATLAB's ``wrapper_case_found`` code does with its copy"""
    import contextlib

    @contextlib.contextmanager
    def ctx():
        orig = D._generate_psfs
        links = []

        def gen(psfs, paths, decon_name, method, dz_psf, dz, psf_gen, uuid, **kw):
            orig(psfs, paths, decon_name, method, dz_psf, dz, psf_gen, uuid, **kw)
            folder = f"{paths[0]}/{decon_name}/psfgen/"
            if method != method.lower() and not case_insensitive(folder):
                low = folder + f"PSF_CamA_{method.lower()}.tif"
                os.link(folder + f"PSF_CamA_{method}.tif", low)
                links.append(low)

        D._generate_psfs = gen
        try:
            yield
        finally:
            D._generate_psfs = orig
        for low in links:
            os.remove(low)

    return ctx()


def run_wrapper(
    d, data, *opts, backend, lone=True, quirks=False, method=None, link_lower=False
):  # fmt: skip
    """the port's wrapper (MATLAB names), its tasks without the generated PSF if ``lone``,
    with ``matlab_quirks`` if ``quirks``, with ``method`` as RLMethod instead of the options',
    and with a lower-case name for the wrapper's PSF file during the run if ``link_lower``"""
    import contextlib

    from petakit5d import matlab

    a = list(opts)
    for i, v in enumerate(opts):
        if isinstance(v, str) and v.lower() == "psffullpaths":
            a[i + 1] = [d + x for x in a[i + 1]]
        if method is not None and isinstance(v, str) and v.lower() == "rlmethod":
            a[i + 1] = method
    rl.clear_otf_cache()
    link = _lower_case_link() if link_lower else contextlib.nullcontext()
    with _without_wrapper_psfs(lone), link, P.using(backend), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        matlab.XR_decon_data_wrapper(
            d + data,
            *a,
            **({"matlab_quirks": True} if quirks else {}),
            **matlab_values(*a),
            fftPadding="none",
        )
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
# own PSF; the port's with matlab_quirks (DC1)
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
                py_kwargs={"backend": _be, "lone": False, "quirks": True},
                inputs={"root": Tree(_TIF, "root")},
                tree=files_tree() if _be == "permissive" else tree(ignore=[FIGURE]),
            )
        )

# the same runs with the wrapper's file found under the lower-case name, as on a case-insensitive
# file system: a first wrapper run into another folder makes the wrapper's file, copied under the
# lower-case name before the run and removed after it. The port's default mode reads the
# wrapper's file under the name as given, on every file system (DC1)
_FOUND_CODE = (
    "d = in{1}; p = [d, in{2}]; a = in(3 : end); "
    "for i = find(cellfun(@(x) ischar(x) && strcmpi(x, 'psfFullpaths'), a)), "
    "a{i + 1} = cellfun(@(x) [d, x], a{i + 1}, 'UniformOutput', false); end; "
    "m = a{find(strcmp(a, 'RLMethod'), 1) + 1}; "
    "XR_decon_data_wrapper(p, a{:}, 'resultDirName', 'first'); "
    "g = [p, 'matlab_decon/psfgen/']; mkdir(g); low = [g, 'PSF_CamA_', lower(m), '.tif']; "
    "copyfile([p, 'first/psfgen/PSF_CamA_', m, '.tif'], low); rmdir([p, 'first'], 's'); "
    "XR_decon_data_wrapper(p, a{:}); "
    "if ~isequal(readtiff(low), readtiff([g, 'PSF_CamA_', m, '.tif'])), "
    "error('wrapperCaseFound:psf', 'the copy is not the wrapper''s PSF'); end; "
    "delete(low); out = {};"
)
for _v, _opts in CASE_VARIANTS:
    for _be in BACKENDS:
        CASES.append(
            Case(
                f"wrapper_case_found.{_v}.{_be}",
                code=_FOUND_CODE,
                args=[InPath("root"), "data/", *WRAPPER_BASE, *_opts],
                nargout=0,
                python=run_wrapper,
                py_kwargs={"backend": _be, "lone": False},
                inputs={"root": Tree(_TIF, "root")},
                tree=files_tree() if _be == "permissive" else tree(ignore=[FIGURE]),
            )
        )


def _with_dz(base, dz):
    """the options with another dz"""
    a = list(base)
    a[a.index("dz") + 1] = dz
    return a


# 'OMW' at dz = dzPSF: no resampling, so the PSF has an empty margin and MATLAB's case-sensitive
# crop (for 'OMW', not for 'omw') shows in the wrapper's file and, as its tasks find that file
# here (a case-insensitive file system), in the result: the port with matlab_quirks and the same
# second name for the wrapper's file
_OMW_DZ_PSF = [InPath("root"), "data/", *_with_dz(WRAPPER_BASE, DZ_PSF), *CASE_VARIANTS[0][1]]
for _be in BACKENDS:
    CASES.append(
        Case(
            f"wrapper_case_found.omw_upper.dz_psf.{_be}",
            code=_FOUND_CODE,
            args=_OMW_DZ_PSF,
            nargout=0,
            python=run_wrapper,
            py_kwargs={"backend": _be, "lone": False, "quirks": True, "link_lower": True},
            inputs={"root": Tree(_TIF, "root")},
            tree=files_tree() if _be == "permissive" else tree(ignore=[FIGURE]),
        )
    )

# MATLAB's whole runs (Linux) with 'OMW' at dz = dzPSF: the wrapper's file cropped, the tasks'
# own PSF not (they do not find the wrapper's file). The port with matlab_quirks gives every file;
# the default ('OMW' uncropped, as 'omw', and read by the tasks) gives the same result, back
# projector, OTF and mask, as neither step resamples (only the two PSF files differ: the
# wrapper's is not cropped, and the tasks make none of their own)
_PSF_FILES = r"(^|.*/)psfgen/PSF_CamA_(OMW|omw)\.tif$"
for _be in BACKENDS:
    for _cid, _kw, _ign in (
        ("wrapper_case.omw_upper.dz_psf", {"quirks": True}, ()),
        ("wrapper_case_default.omw_upper.dz_psf", {}, (_PSF_FILES,)),
    ):
        CASES.append(
            Case(
                f"{_cid}.{_be}",
                code=_WRAPPER_CODE,
                args=_OMW_DZ_PSF,
                nargout=0,
                python=run_wrapper,
                py_kwargs={"backend": _be, "lone": False, **_kw},
                inputs={"root": Tree(_TIF, "root")},
                tree=files_tree(ignore=_ign)
                if _be == "permissive"
                else tree(ignore=[FIGURE, *_ign]),
            )
        )

# the port's default with 'OMW' against MATLAB's runs with 'omw' (the same PSF, any step): the
# same files but the name of the wrapper's PSF file and the method in the parameter files. At
# dz > dzPSF MATLAB's wrapper.omw.skewed_false reference (the same MATLAB call); at dz = dzPSF
# its own
_OMW_NAME = [
    (r"/psfgen/PSF_CamA_OMW\.tif$", "/psfgen/PSF_CamA_omw.tif"),
    # (the method in parameters.json's text and parameters.mat's value)
    (r'"RLMethod": "OMW"', '"RLMethod": "omw"'),
    (r"^OMW$", "omw"),
]
for _v, _args in (
    ("skewed_false", [InPath("root"), "data/", *WRAPPER_BASE, *_OMW, "skewed", False]),
    ("dz_psf", [InPath("root"), "data/", *_with_dz(WRAPPER_BASE, DZ_PSF), *_OMW, "skewed", False]),
):
    for _be in BACKENDS:
        CASES.append(
            Case(
                f"wrapper_omw_upper.{_v}.{_be}",
                code=_WRAPPER_CODE,
                args=_args,
                nargout=0,
                python=run_wrapper,
                py_kwargs={"backend": _be, "lone": False, "method": "OMW"},
                inputs={"root": Tree(_TIF, "root")},
                tree=files_tree(masks=_OMW_NAME)
                if _be == "permissive"
                else tree(ignore=[FIGURE], masks=_OMW_NAME),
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
            **matlab_values(*opts),
            fftPadding="none",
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


def _permissive_psf(*args, **kwargs) -> np.ndarray:
    """``wrapper_psf`` on the permissive backend, the one ``_frame`` and the lone tasks run on:
    both sides of a comparison on one backend, whatever the session's (the 'masked' generation
    keeps the voxels above a threshold near rounding level, so the two backends' PSFs can differ
    by whole voxels, not only in their last bits)"""
    from petakit5d.decon.rl_file import wrapper_psf

    with P.using("permissive"):
        return wrapper_psf(*args, **kwargs)


@pytest.mark.parametrize("variant", BLOCK_VARIANTS, ids=[v[0] for v in BLOCK_VARIANTS])
def test_lone_block_makes_the_wrappers_filters(tmp_path, variant):
    """a block task without the wrapper's generated PSF makes it as the wrapper does, and its
    back projector, OTF and mask and its result are those of the block with the wrapper's files
    (RL; OMW with skewed true and false): a block task replayed alone"""
    _, opts = variant
    method = opts[1]
    d1, d2, d3 = (_root(tmp_path, n, zarr=True) for n in ("wrapper", "lone", "quirks"))
    with P.using("permissive"):
        _wrapper_psfs(d1, method)
    for d, quirks in ((d1, False), (d2, False), (d3, True)):
        run_block(d, FSN + ".zarr", XY, DZ, *BLOCK_BASE, *opts, backend="permissive", quirks=quirks)
    assert os.path.isfile(f"{d2}decon/psfgen/PSF_CamA_{method}.tif")
    _same_files(d1, d2, "decon")
    # (MATLAB's lone block: RLdecon's own PSF at dz sind(angle), not the wrapper's)
    rep = compare_trees(scan_tree(d1 + "decon"), scan_tree(d3 + "decon"), tree(ignore=[FIGURE]))
    assert not rep.ok


_OMW_UPPER = ["RLMethod", "OMW", "wienerAlpha", 0.005, "OTFCumThresh", 0.9, "skewed", False]
# a method name not in lower case: the tasks read and make the wrapper's file under that name
LONE_VARIANTS = [
    *WRAPPER_VARIANTS,
    ("case.omw_upper", _OMW_UPPER, _TIF),
    ("case.simplified_capital", ["RLMethod", "Simplified"], _TIF),
    ("case.inplace.omw_upper", [*_IN_PLACE, *_OMW_UPPER], _ZARR),
    ("case.inplace.simplified_capital", [*_IN_PLACE, "RLMethod", "Simplified"], _ZARR),
    ("case.inmemory.simplified_capital", [*_IN_MEMORY, "RLMethod", "Simplified"], _TIF),
]


@pytest.mark.parametrize("variant", LONE_VARIANTS, ids=[v[0] for v in LONE_VARIANTS])
def test_lone_tasks_match_the_wrapper_run(tmp_path, variant):
    """the wrapper's tasks started without its generated PSF (the frame task, its in-place
    controller and blocks, its in-memory batches) write what the wrapper's run writes, bit for
    bit: RL, OMW with skewed true and false, deconRotate, in-place RL and OMW, in-memory, and
    with method names not in lower case (the wrapper's file is named with the name as given)"""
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
                "DeconIter", 2, "RLMethod", "simplified", matlab_quirks=quirks,
            )  # fmt: skip
        shapes[name] = read_tiff(d + "data/matlab_decon/psfgen/PSF_CamA_simplified.tif")
    assert np.array_equal(shapes["port"], _permissive_psf(psf_raw(), DZ_PSF, DZ, "simplified"))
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


def wrapper_crops(method: str, quirks: bool = False) -> bool:
    """whether the decon wrapper crops its generated PSF to its support for this method name
    (the one place the tests keep that decision): every method but OMW, whatever the name's
    case (DC1); with matlab_quirks MATLAB's case-sensitive test, every name but exactly 'omw'
    ('OMW' is cropped)"""
    return (method if quirks else method.lower()) != "omw"


@pytest.mark.parametrize("quirks", [False, True], ids=["default", "quirks"])
@pytest.mark.parametrize("method", ["omw", "OMW", "simplified", "Simplified", "original"])
def test_wrapper_psf_is_cropped_except_for_omw(method, quirks):
    """the wrapper's PSF is cropped to its support as ``wrapper_crops`` says (a PSF with an
    empty margin, not resampled: the resampling's ringing fills the margin), as decon_dataset
    writes it"""
    from petakit5d.decon import psf as Pf
    from petakit5d.decon.rl_file import wrapper_psf

    raw = np.zeros((31, 45, 41), np.uint16)
    raw[:, 7:38, 5:36] = psf_raw()
    full = Pf.generate_psf(raw.astype(np.float32), DZ_PSF, DZ_PSF, 1.5, "masked")
    got = wrapper_psf(raw, DZ_PSF, DZ_PSF, method, matlab_quirks=quirks)
    want = Pf.crop_psf_support(full) if wrapper_crops(method, quirks) else full
    assert np.array_equal(got, want)
    assert (got.shape[1:] != full.shape[1:]) == wrapper_crops(method, quirks)


@pytest.mark.parametrize("quirks", [False, True], ids=["default", "quirks"])
def test_the_wrappers_omw_file_at_dz_psf(tmp_path, quirks):
    """the wrapper with 'OMW' at dz = dzPSF writes psfgen/PSF_CamA_OMW.tif cropped as
    ``wrapper_crops`` says: not in the default mode (as 'omw'), cropped with matlab_quirks
    (MATLAB's case-sensitive test)"""
    from petakit5d.decon.rl_file import wrapper_psf
    from petakit5d.io import read_tiff

    d = _root(tmp_path, "r")
    base = _with_dz(WRAPPER_BASE, DZ_PSF)
    run_wrapper(d, "data/", *base, *_OMW_UPPER, backend="permissive", lone=False, quirks=quirks)
    got = read_tiff(d + "data/matlab_decon/psfgen/PSF_CamA_OMW.tif")
    want = wrapper_psf(psf_raw(), DZ_PSF, DZ_PSF, "OMW", matlab_quirks=quirks)
    assert np.array_equal(got, want)
    assert (got.shape != (31, 31, 31)) == wrapper_crops("OMW", quirks)


@pytest.mark.parametrize("rl_method", ["simplified", "Simplified"])
@pytest.mark.parametrize("method", ["inmemory", "inplace"])
def test_frame_task_passes_quirks_to_the_large_file_functions(tmp_path, method, rl_method):
    """XR_RLdeconFrame3D's large-file paths without the wrapper's file: the port's make it,
    named with the method as given (the wrapper's name), whatever its case; with matlab_quirks
    (MATLAB's batches and blocks generate their own) they don't"""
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
        made[name] = sorted(n for n in os.listdir(d + "decon/psfgen") if n.endswith(".tif"))
    # (the listing: the names as written, also on a case-insensitive file system)
    assert made["port"][-1] == f"PSF_CamA_{rl_method}.tif"
    assert not any(n.lower() == "psf_cama_simplified.tif" for n in made["quirks"])
    assert sum(n.lower() == "psf_cama_simplified.tif" for n in made["port"]) == 1


def _frame(d, *opts, quirks=False, psf="psf/PSF_CamA.tif", dz=DZ):
    """XR_RLdeconFrame3D of the root's frame into data/matlab_decon (MATLAB names), with
    MATLAB's default method 'simplified' unless ``opts`` name one (the last value wins; DC3)"""
    from petakit5d import matlab

    rl.clear_otf_cache()
    with P.using("permissive"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        matlab.XR_RLdeconFrame3D(
            d + "data/" + FSN + ".tif", XY, dz, "", "PSFfile", d + psf, "dzPSF", DZ_PSF,
            "Background", BG, "EdgeErosion", 0, "parseCluster", False, "DeconIter", 1,
            "RLMethod", "simplified", *opts, matlab_quirks=quirks,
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


def test_a_method_in_another_case_uses_the_wrappers_psf(tmp_path):
    """XR_RLdeconFrame3D with 'Simplified' (dz > dzPSF): the port's task makes and reads the
    wrapper's file under that name (psfgen/PSF_CamA_Simplified.tif, at dz), so its result is the
    one with 'simplified'; with matlab_quirks it looks for the lower-case name and makes RLdecon's
    own PSF (more planes), as MATLAB's (DC1)"""
    from petakit5d.io import read_tiff

    roots = {}
    for name, method, quirks in (
        ("lower", "simplified", False),
        ("capital", "Simplified", False),
        ("quirks", "Simplified", True),
    ):
        d = _root(tmp_path, name)
        _frame(d, "RLMethod", method, quirks=quirks)
        roots[name] = d
    g = "data/matlab_decon/psfgen/"
    assert os.listdir(roots["capital"] + g) == ["PSF_CamA_Simplified.tif"]
    port = read_tiff(roots["capital"] + g + "PSF_CamA_Simplified.tif")
    assert np.array_equal(port, _permissive_psf(psf_raw(), DZ_PSF, DZ, "Simplified"))
    assert os.listdir(roots["quirks"] + g) == ["PSF_CamA_simplified.tif"]
    assert read_tiff(roots["quirks"] + g + "PSF_CamA_simplified.tif").shape[0] > port.shape[0]
    _same_files(roots["lower"], roots["capital"], "data/matlab_decon", ignore=[r"(^|.*/)psfgen/.*"])
    rep = _files_report(
        roots["capital"] + "data/matlab_decon", roots["quirks"] + "data/matlab_decon",
        roots["capital"], roots["quirks"], ignore=[r"(^|.*/)psfgen/.*"],
    )  # fmt: skip
    assert not rep.ok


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
    assert np.array_equal(psf, _permissive_psf(psf_raw(), DZ_PSF, DZ, "simplified"))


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


@pytest.mark.parametrize("quirks", [False, True], ids=["default", "quirks"])
def test_a_method_in_another_case_finds_the_wrappers_file_on_a_case_insensitive_fs(
    tmp_path, quirks
):
    """the wrapper with 'OMW' writes psfgen/PSF_CamA_OMW.tif. The port's tasks read it under
    that name: the wrapper's PSF (16 planes) on a case-sensitive and a case-insensitive file
    system alike (simulated here by a second, lower-case name for the wrapper's file). With
    matlab_quirks they look for PSF_CamA_omw.tif, as MATLAB's: on a case-insensitive file system
    the wrapper's file, on a case-sensitive one nothing, and they make RLdecon's own PSF (29
    planes; the wrapper_case.* cases)"""
    from petakit5d.io import read_tiff

    planes = {}
    for name, insensitive in (("insensitive", True), ("sensitive", False)):
        d = _root(tmp_path, name)
        run_wrapper(
            d, "data/", *WRAPPER_BASE, *_OMW_UPPER, backend="permissive", lone=False,
            quirks=quirks, link_lower=insensitive,
        )  # fmt: skip
        g = d + "data/matlab_decon/psfgen/"
        bp = read_tiff(g + "PSF_CamA_back_projector_alpha_0.005000_otf_cum_thresh_0.900000.tif")
        planes[name] = (read_tiff(g + "PSF_CamA_OMW.tif").shape[0], bp.shape[0])
        if not quirks and not insensitive:
            # (no file under the lower-case name: the listing, as written)
            assert "PSF_CamA_omw.tif" not in os.listdir(g)
    # (the wrapper's PSF: 16 planes; RLdecon's own: 29)
    assert planes["insensitive"] == (16, 16)
    if not quirks:
        assert planes["sensitive"] == (16, 16)
    elif not case_insensitive(tmp_path):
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


_OMW_OPTS = ["wienerAlpha", 0.005, "OTFCumThresh", 0.9, "skewed", False]


def test_a_lone_omw_task_at_dz_psf_uses_the_wrappers_crop(tmp_path):
    """a lone frame task with 'OMW' at dz = dzPSF (no resampling: the PSF has an empty margin):
    its file PSF_CamA_OMW.tif is the wrapper's PSF for 'OMW', cropped as ``wrapper_crops`` says,
    and its result differs from the 'omw' task's exactly when the two crop decisions differ"""
    from petakit5d.decon import psf as Pf
    from petakit5d.decon.rl_file import wrapper_psf
    from petakit5d.io import read_tiff

    roots = {}
    # (folder names that differ in more than the case: one folder on macOS and Windows else)
    for method, folder in (("OMW", "upper"), ("omw", "lower")):
        d = _root(tmp_path, folder)
        _frame(d, "RLMethod", method, *_OMW_OPTS, dz=DZ_PSF)
        roots[method] = d
    g = "data/matlab_decon/psfgen/"
    got = read_tiff(roots["OMW"] + g + "PSF_CamA_OMW.tif")
    assert np.array_equal(got, wrapper_psf(psf_raw(), DZ_PSF, DZ_PSF, "OMW"))
    full = Pf.generate_psf(psf_raw().astype(np.float32), DZ_PSF, DZ_PSF, 1.5, "masked")
    assert (got.shape != full.shape) == wrapper_crops("OMW")
    assert "PSF_CamA_omw.tif" not in os.listdir(roots["OMW"] + g)
    rep = compare_trees(
        scan_tree(roots["OMW"] + "data/matlab_decon"),
        scan_tree(roots["omw"] + "data/matlab_decon"),
        tree(ignore=[FIGURE, r"(^|.*/)psfgen/.*"]),
    )
    assert rep.ok == (wrapper_crops("OMW") == wrapper_crops("omw"))


def _drop_result(d: str) -> None:
    """the frame's result and its MIP removed (a failed or a new frame)"""
    dec = d + "data/matlab_decon/"
    os.remove(dec + FSN + ".tif")
    os.remove(dec + "MIPs/" + FSN + "_MIP_z.tif")


@pytest.mark.parametrize("simulated", [False, True], ids=["fs", "simulated_insensitive"])
def test_a_stale_back_projector_is_made_again(tmp_path, simulated):
    """a folder that MATLAB on Linux (here matlab_quirks) deconvolved with 'OMW' holds RLdecon's
    own PSF's back projector (29 planes); a default run into it reads the wrapper's PSF (16
    planes) and makes the back projector again (warning petakit5d:decon:staleBackProjector), so
    its files and result are a clean default run's. With matlab_quirks a back projector of
    another PSF is reused, as MATLAB's. On a case-insensitive file system (macOS, Windows)
    MATLAB's and quirks' tasks find the wrapper's file under the lower-case name, so the folder
    holds the wrapper's PSF's back projector (16 planes), which the default reuses: the same
    files as a clean default run there too (``simulated``: a second, lower-case name for the
    wrapper's file during the quirks runs, as on such a file system)"""
    from petakit5d.io import read_tiff

    # (RLdecon's own PSF at dz sind(angle) on a case-sensitive file system; the wrapper's else)
    insensitive = case_insensitive(tmp_path)
    own = 16 if insensitive or simulated else 29

    bp = "data/matlab_decon/psfgen/PSF_CamA_back_projector_alpha_0.005000_otf_cum_thresh_0.900000"
    bp += ".tif"
    clean = _root(tmp_path, "clean")
    run_wrapper(clean, "data/", *WRAPPER_BASE, *_OMW_UPPER, backend="permissive", lone=False)
    stale = _root(tmp_path, "stale")
    run_wrapper(
        stale, "data/", *WRAPPER_BASE, *_OMW_UPPER, backend="permissive", lone=False, quirks=True,
        link_lower=simulated,
    )  # fmt: skip
    assert read_tiff(stale + bp).shape[0] == own
    _drop_result(stale)
    run_wrapper(stale, "data/", *WRAPPER_BASE, *_OMW_UPPER, backend="permissive", lone=False)
    assert read_tiff(stale + bp).shape[0] == 16
    _same_files(clean, stale, "data/matlab_decon", ignore=[r"(^|.*/)psfgen/PSF_CamA_omw\.tif$"])
    # (quirks: MATLAB's reuse of the default run's back projector, 16 planes, with its own PSF)
    _drop_result(clean)
    with open(clean + bp, "rb") as f:
        before = f.read()
    run_wrapper(
        clean, "data/", *WRAPPER_BASE, *_OMW_UPPER, backend="permissive", lone=False, quirks=True,
        link_lower=simulated,
    )  # fmt: skip
    with open(clean + bp, "rb") as f:
        assert f.read() == before
    # (the PSF quirks' tasks read: their own, or the wrapper's file under the other name; the
    # simulation's second name is gone after the run)
    used = "PSF_CamA_OMW.tif" if simulated and not insensitive else "PSF_CamA_omw.tif"
    assert read_tiff(clean + "data/matlab_decon/psfgen/" + used).shape[0] == own


def test_a_stale_back_projector_warns(tmp_path):
    """the remake of a back projector of another PSF says so, and its remade file passes"""
    from petakit5d.decon import backprojector as B
    from petakit5d.decon.rl_file import _bp_check, bp_shapes

    folder = str(tmp_path / "g") + "/"
    os.makedirs(folder)
    psf = np.ascontiguousarray(psf_raw().astype(np.float32))
    kw = {
        "wiener_alpha": 0.005,
        "otf_cum_thresh": 0.9,
        "skewed": False,
        "hann_win_bounds": (0.8, 1.0),
    }
    bp = B.backprojector_file_names(folder, "p", 0.005, 0.9, (0.8, 1.0))["bp"]
    other = np.ascontiguousarray(psf[::-1, ::-1].copy())
    B.omw_backprojector_files(other, folder, "p", 0.005, 0.9, False, (0.8, 1.0), "p", False)
    with pytest.warns(UserWarning) as rec:
        b = B.omw_backprojector_files(
            psf, folder, "p", 0.005, 0.9, False, (0.8, 1.0), "p", False,
            check=_bp_check(psf, kw, bp, bp_shapes(psf, [])),
        ).b_omw  # fmt: skip
    ids = [getattr(w.message, "identifier", "") for w in rec]
    assert ids.count("petakit5d:decon:staleBackProjector") == 1
    st = os.stat(bp).st_mtime_ns
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        again = B.omw_backprojector_files(
            psf, folder, "p", 0.005, 0.9, False, (0.8, 1.0), "p", False,
            check=_bp_check(psf, kw, bp, bp_shapes(psf, [])),
        ).b_omw  # fmt: skip
    assert not [w for w in rec if getattr(w.message, "identifier", "").endswith("Projector")]
    assert np.array_equal(np.asarray(again), np.asarray(b))
    assert os.stat(bp).st_mtime_ns == st


def test_without_psf_gen_the_raw_psf_keeps_matlabs_name(tmp_path):
    """psfGen false with 'Simplified': the raw PSF (cropped to the data) is saved under MATLAB's
    lower-case name, in both modes (not DC1's generated PSF), and the files are MATLAB's"""
    roots = {}
    for name, quirks in (("default", False), ("quirks", True)):
        d = _root(tmp_path, name)
        _frame(d, "RLMethod", "Simplified", "psfGen", False, quirks=quirks)
        roots[name] = d
    assert os.listdir(roots["default"] + "data/matlab_decon/psfgen") == ["PSF_CamA_simplified.tif"]
    _same_files(roots["quirks"], roots["default"], "data/matlab_decon")


@pytest.mark.parametrize("func", ["memory", "place", "block"])
def test_wrapper_method_must_be_the_method(tmp_path, func):
    """wrapper_method names the wrapper's file of the method: another method's name is refused
    (petakit5d:decon:wrapperMethod) before anything is read or written"""
    from petakit5d.decon import block, large

    d = _root(tmp_path, "r", zarr=True)
    frame_fn = d + "data/" + FSN + ".zarr"
    psf_fn = d + "psf/PSF_CamA.tif"
    out = d + "decon/"
    calls = {
        "memory": lambda: large.decon_large_in_memory(
            frame_fn, psf_fn, out + "x.tif", XY, DZ, rl_method="omw", wrapper_method="Simplified"
        ),
        "place": lambda: large.decon_large_in_place(
            frame_fn, XY, DZ, out, psf_fn, rl_method="omw", wrapper_method="Simplified"
        ),
        "block": lambda: block.decon_zarr_block(
            [0], frame_fn, psf_fn, out + "x.zarr", out + "f/b.mat", [[0, 0, 0, 1, 1, 1]],
            [[0, 0, 0, 1, 1, 1]], XY, DZ, rl_method="simplified", wrapper_method="OMW",
        ),
    }  # fmt: skip
    with pytest.raises(large.DeconLargeError) as err:
        calls[func]()
    assert err.value.identifier == "petakit5d:decon:wrapperMethod"
    assert not os.path.exists(out)
    large.check_wrapper_method("OMW", "omw")
    large.check_wrapper_method(None, "omw")


def test_a_back_projector_of_the_psf_cropped_to_the_data_is_reused(tmp_path):
    """data with fewer planes than the PSF: the back projector is made from the PSF cropped to
    the data, and a second frame task of that size reuses it (it fits the cropped PSF), with no
    warning, as MATLAB's"""
    from petakit5d import matlab
    from petakit5d.io import read_tiff

    d = _root(tmp_path, "thin")
    write_tiff(d + "data/" + FSN + ".tif", frame(3, shape=(12, 48, 44)))
    dec = d + "data/matlab_decon/"
    bp = dec + "psfgen/PSF_CamA_back_projector_alpha_0.005000_otf_cum_thresh_0.900000.tif"
    for k in range(2):
        rl.clear_otf_cache()
        with P.using("permissive"), warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            matlab.XR_RLdeconFrame3D(
                d + "data/" + FSN + ".tif", XY, DZ_PSF, "", "PSFfile", d + "psf/PSF_CamA.tif",
                "dzPSF", DZ_PSF, "Background", BG, "EdgeErosion", 0, "parseCluster", False,
                "DeconIter", 1, "RLMethod", "omw", *_OMW_OPTS,
            )  # fmt: skip
        ids = [getattr(w.message, "identifier", "") for w in rec]
        assert "petakit5d:decon:staleBackProjector" not in ids
        assert read_tiff(bp).shape[0] == 12
        if k == 0:
            st = os.stat(bp).st_mtime_ns
            _drop_result(d)
    assert os.stat(bp).st_mtime_ns == st


def _frame_ids(d, shape, quirks, *extra, seed=7):
    """XR_RLdeconFrame3D with OMW at dz = dzPSF on a frame of ``shape`` (the warnings' ids)"""
    from petakit5d import matlab

    write_tiff(d + "data/" + FSN + ".tif", frame(seed, shape=shape))
    rl.clear_otf_cache()
    with P.using("permissive"), warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        matlab.XR_RLdeconFrame3D(
            d + "data/" + FSN + ".tif", XY, DZ_PSF, "", "PSFfile", d + "psf/PSF_CamA.tif",
            "dzPSF", DZ_PSF, "Background", BG, "EdgeErosion", 0, "parseCluster", False,
            "DeconIter", 2, "RLMethod", "omw", *_OMW_OPTS, *extra, matlab_quirks=quirks,
        )  # fmt: skip
    return [getattr(w.message, "identifier", "") for w in rec]


_STALE = ("petakit5d:decon:staleBackProjector", "petakit5d:decon:stalePsf")


def test_batches_reuse_the_first_batchs_back_projector(tmp_path):
    """a fresh in-memory run with 'omw' whose batches crop the PSF differently (a volume
    narrower than the PSF in x, a last z batch shorter than it): the later batches reuse the
    first batch's back projector, as MATLAB's (here quirks: the same PSF), with no warning, and
    the files are MATLAB's"""
    roots = {}
    for name, quirks in (("default", False), ("quirks", True)):
        d = _root(tmp_path, name)
        ids = _frame_ids(
            d, (40, 48, 24), quirks, "largeFile", True, "largeMethod", "inmemory",
            "batchSize", [64, 64, 32],
        )  # fmt: skip
        assert not [i for i in ids if i in _STALE]
        roots[name] = d
    # (the default's batches make the wrapper's PSF file, where MATLAB's write none)
    _same_files(
        roots["quirks"], roots["default"], "data/matlab_decon",
        ignore=[r"(^|.*/)psfgen/PSF_CamA_omw\.tif$"],
    )  # fmt: skip


def test_one_plane_back_projector_is_reused(tmp_path):
    """one-plane frames: the back projector reads back from its tiff as (y, x), and is still
    taken as the PSF's (no warning, not written again)"""
    d = _root(tmp_path, "single")
    bp = d + "data/matlab_decon/psfgen/" + _BP_NAME
    for k in range(2):
        ids = _frame_ids(d, (1, 48, 44), False, seed=11 + k)
        assert not [i for i in ids if i in _STALE]
        if k == 0:
            st = os.stat(bp).st_mtime_ns
        os.remove(d + "data/matlab_decon/" + FSN + ".tif")
    assert os.stat(bp).st_mtime_ns == st


_BP_NAME = "PSF_CamA_back_projector_alpha_0.005000_otf_cum_thresh_0.900000.tif"


def test_a_lone_task_replaces_a_stale_cropped_omw_psf(tmp_path):
    """a folder that MATLAB's wrapper (here matlab_quirks) made with 'OMW' at dz = dzPSF holds
    its cropped PSF_CamA_OMW.tif; a lone default task with 'OMW' makes the wrapper's PSF again
    (the default crop rule: not cropped; warning petakit5d:decon:stalePsf) and its result is a
    clean default run's"""
    base = _with_dz(WRAPPER_BASE, DZ_PSF)
    clean = _root(tmp_path, "clean")
    run_wrapper(clean, "data/", *base, *_OMW_UPPER, backend="permissive", lone=False)
    stale = _root(tmp_path, "stale")
    run_wrapper(stale, "data/", *base, *_OMW_UPPER, backend="permissive", lone=False, quirks=True)
    _drop_result(stale)
    from petakit5d import matlab

    rl.clear_otf_cache()
    with P.using("permissive"), warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        matlab.XR_RLdeconFrame3D(
            stale + "data/" + FSN + ".tif", XY, DZ_PSF, "", "PSFfile", stale + "psf/PSF_CamA.tif",
            "dzPSF", DZ_PSF, "Background", BG, "EdgeErosion", 0, "parseCluster", False,
            "DeconIter", 2, *_OMW_UPPER, "fftPadding", "none",
            "gpuSpectra", "full",  # (as run_wrapper's)
        )  # fmt: skip
    ids = [getattr(w.message, "identifier", "") for w in rec]
    assert ids.count("petakit5d:decon:stalePsf") == 1
    _same_files(clean, stale, "data/matlab_decon", ignore=[r"(^|.*/)psfgen/PSF_CamA_omw\.tif$"])


@pytest.mark.parametrize("scale, kept", [(1 + 1e-6, True), (1.0, True), (1.01, False)])
def test_the_wrappers_psf_file_check(tmp_path, scale, kept):
    """a lone default task with an existing wrapper's file: one within FILE_CHECK_REL_L2 of the
    wrapper's PSF (e.g. MATLAB's, which differs at most by its FFTs' rounding) is read as it is,
    one beyond it made again"""
    from petakit5d.decon.rl_file import FILE_CHECK_REL_L2
    from petakit5d.io import read_tiff

    assert 1e-5 < FILE_CHECK_REL_L2 < 1e-2
    d = _root(tmp_path, "r")
    fn = d + "data/matlab_decon/psfgen/PSF_CamA_simplified.tif"
    os.makedirs(os.path.dirname(fn))
    want = _permissive_psf(psf_raw(), DZ_PSF, DZ, "simplified")
    have = (want.astype(np.float64) * scale).astype(np.float32)
    write_tiff(fn, have)
    st = os.stat(fn).st_mtime_ns
    _frame(d)
    assert (os.stat(fn).st_mtime_ns == st) == kept
    assert np.array_equal(read_tiff(fn), have if kept else want)


@pytest.mark.parametrize("how", ["wrapper", "lone"])
def test_a_fresh_omw_run_makes_no_stale_file(tmp_path, how):
    """a fresh default run with 'OMW' at dz = dzPSF (the wrapper's run, and a lone frame task)
    makes the wrapper's PSF under the default crop rule at once: no file is made again"""
    from petakit5d import matlab
    from petakit5d.decon.rl_file import wrapper_psf
    from petakit5d.io import read_tiff

    d = _root(tmp_path, how)
    rl.clear_otf_cache()
    with P.using("permissive"), warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        if how == "wrapper":
            a = _with_dz(WRAPPER_BASE, DZ_PSF)
            a[a.index("psfFullpaths") + 1] = [d + "psf/PSF_CamA.tif"]
            matlab.XR_decon_data_wrapper(d + "data/", *a, *_OMW_UPPER)
        else:
            matlab.XR_RLdeconFrame3D(
                d + "data/" + FSN + ".tif", XY, DZ_PSF, "", "PSFfile", d + "psf/PSF_CamA.tif",
                "dzPSF", DZ_PSF, "Background", BG, "EdgeErosion", 0, "parseCluster", False,
                "DeconIter", 1, *_OMW_UPPER,
            )  # fmt: skip
    ids = [getattr(w.message, "identifier", "") for w in rec]
    assert not [i for i in ids if i in _STALE]
    got = read_tiff(d + "data/matlab_decon/psfgen/PSF_CamA_OMW.tif")
    assert np.array_equal(got, wrapper_psf(psf_raw(), DZ_PSF, DZ_PSF, "OMW"))


def test_a_back_projector_of_the_support_cropped_psf_is_made_again(tmp_path):
    """a folder that MATLAB on macOS or Windows (here matlab_quirks with a second, lower-case name
    for the wrapper's file) made with 'OMW' at dz = dzPSF holds the cropped PSF's back projector,
    OTF and mask (19 x 15 x 15); a default run into it (the wrapper's PSF not cropped) makes the
    three again, as its data does not crop the PSF to that shape: a clean default run's files"""
    from petakit5d.io import read_tiff

    base = _with_dz(WRAPPER_BASE, DZ_PSF)
    clean = _root(tmp_path, "clean")
    run_wrapper(clean, "data/", *base, *_OMW_UPPER, backend="permissive", lone=False)
    stale = _root(tmp_path, "stale")
    run_wrapper(
        stale, "data/", *base, *_OMW_UPPER, backend="permissive", lone=False, quirks=True,
        link_lower=True,
    )  # fmt: skip
    g = stale + "data/matlab_decon/psfgen/"
    assert read_tiff(g + _BP_NAME).shape == (19, 15, 15)
    _drop_result(stale)
    run_wrapper(stale, "data/", *base, *_OMW_UPPER, backend="permissive", lone=False)
    assert read_tiff(g + _BP_NAME).shape == (31, 31, 31)
    assert read_tiff(g + "PSF_CamA_OTF.tif").shape == (31, 31, 31)
    _same_files(clean, stale, "data/matlab_decon")


@pytest.mark.parametrize("first", [True, False], ids=["true_then_false", "false_then_true"])
def test_a_back_projector_of_other_settings_is_made_again(tmp_path, first):
    """a back projector made with another skewed (which its file name does not record): the
    default makes it again (DC1's stated difference), so a run equals a clean one with its own
    settings; with matlab_quirks it is reused, as MATLAB's"""
    opts_t = ["RLMethod", "omw", "wienerAlpha", 0.005, "OTFCumThresh", 0.9, "skewed", first]
    opts_f = [*opts_t[:-1], not first]
    clean = _root(tmp_path, "clean")
    run_wrapper(clean, "data/", *WRAPPER_BASE, *opts_f, backend="permissive", lone=False)
    roots = {}
    for name, quirks in (("default", False), ("quirks", True)):
        d = _root(tmp_path, name)
        run_wrapper(d, "data/", *WRAPPER_BASE, *opts_t, backend="permissive", lone=False)
        _drop_result(d)
        with open(d + "data/matlab_decon/psfgen/" + _BP_NAME, "rb") as f:
            before = f.read()
        run_wrapper(
            d, "data/", *WRAPPER_BASE, *opts_f, backend="permissive", lone=False, quirks=quirks
        )
        with open(d + "data/matlab_decon/psfgen/" + _BP_NAME, "rb") as f:
            roots[name] = (d, f.read() == before)
    assert roots["default"][1] is False
    _same_files(clean, roots["default"][0], "data/matlab_decon")
    assert roots["quirks"][1] is True


@pytest.mark.parametrize("fails", [1, 2])
@pytest.mark.parametrize("which", ["psf", "bp"])
def test_a_failed_read_of_an_existing_file_is_retried_then_raises(
    tmp_path, monkeypatch, fails, which
):
    """the default reads the wrapper's PSF file and the back projector again once if a read
    fails (a file another task is replacing), and raises if it fails again: never RLdecon's own
    PSF. With matlab_quirks a failed PSF read goes on with RLdecon's own, as MATLAB's"""
    from petakit5d.decon import psf as Pf

    d = _root(tmp_path, "r")
    opts = ["RLMethod", "omw", *_OMW_OPTS]
    _frame(d, *opts)
    ref = _root(tmp_path, "ref")
    _frame(ref, *opts)
    _drop_result(d)
    name = "PSF_CamA_omw.tif" if which == "psf" else _BP_NAME
    real, calls = Pf.read_tiff_cached, []

    def flaky(path):
        if os.fspath(path).endswith("/" + name):
            calls.append(path)
            if len(calls) <= fails:
                raise OSError(116, "Stale file handle")
        return real(path)

    monkeypatch.setattr(Pf, "read_tiff_cached", flaky)
    if fails == 1:
        _frame(d, *opts)
        assert len(calls) >= 2
        _same_files(ref, d, "data/matlab_decon")
    else:
        with pytest.raises(OSError):
            _frame(d, *opts)
        assert len(calls) == 2
        assert not os.path.exists(d + "data/matlab_decon/" + FSN + ".tif")


def test_quirks_keep_matlabs_fallback_for_a_failed_psf_read(tmp_path, monkeypatch):
    """with matlab_quirks a generated PSF that cannot be read is printed and RLdecon goes on with
    its own PSF, as MATLAB's catch"""
    from petakit5d.decon import psf as Pf

    d = _root(tmp_path, "r")
    _frame(d, quirks=True)
    _drop_result(d)
    real = Pf.read_tiff_cached

    def broken(path):
        if os.fspath(path).endswith("/PSF_CamA_simplified.tif"):
            raise OSError(116, "Stale file handle")
        return real(path)

    monkeypatch.setattr(Pf, "read_tiff_cached", broken)
    _frame(d, quirks=True)
    assert os.path.isfile(d + "data/matlab_decon/" + FSN + ".tif")
