"""Deconvolution of datasets (petakit5d.decon.dataset.decon_dataset) against MATLAB's
XR_decon_data_wrapper (the oracle tree's, on the CPU, in local mode).

Oracle cases: XR_decon_data_wrapper on folders of frames of blurred beads (DeconWrapperTest's
light-sheet tiles, 48 x 44 x 32) with one PSF per camera, through
``petakit5d.matlab.XR_decon_data_wrapper``; the files written are compared (results, MIPs,
generated PSFs, back projectors, masks, info files, parameters.mat and parameters.json): RL and
OMW, tiff and zarr, uint16 and single; two channels with their own PSFs, backgrounds and OMW
parameters; the first time point's erosion; two datasets with their own iterations; PSFs
resampled to the data's z step; psfGen off; deconRotate; overwrite and existing results; the
widefield demo's settings; parameters with long decimals (MATLAB's rounding in the function
string); and the error for a missing PSF. Each runs on both CPU FFT backends (``.exact``:
MATLAB's bits; ``.permissive``: decision record 0006).

The pytest functions port DeconWrapperTest's methods in intent: the outputs against the decon
functions, and the cluster mode against the fake Slurm (jobs.single's single jobs, task runners,
waits, GPU jobs of several files, the OMW back projector made once).
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
import warnings
from pathlib import Path

import numpy as np
import pytest

from petakit5d import fft as P
from petakit5d.core.paths import slash_path
from petakit5d.decon import dataset as D
from petakit5d.decon import edges, rl
from petakit5d.decon import file as DF
from petakit5d.decon.dataset import DeconDatasetError
from petakit5d.jobs import config, single
from petakit5d.jobs import files as jfiles
from petakit5d.testing import oracle, slurm_fake
from petakit5d.testing.cases import Case, InPath, Tree
from petakit5d.testing.compare import tol, tree
from petakit5d.testing.fft_reference import digests_hold_here
from petakit5d.testing.matlab_defaults import matlab_values
from petakit5d.testing.slurm_fake import SLURM_JOB_VARIABLES, hide_slurm
from petakit5d.testing.synth import CounterRNG, beads, decon_psf, write_tiff, write_zarr_matlab

fake_slurm = slurm_fake.fake_slurm  # (the fixture)

BACKENDS = ("exact", "permissive")
XY, DZ, BG = 0.108, 0.2, 100
IM = (32, 48, 44)  # (z, y, x): MATLAB's 48 x 44 x 32
BLUR = (math.sqrt(0.8**2 + 2.0**2), math.sqrt(0.8**2 + 1.5**2))  # (z, yx)
POSIX = pytest.mark.skipif(os.name == "nt", reason="The fake Slurm needs a POSIX shell.")


def fsn(cam: str, t: int, x: int = 0) -> str:
    return (
        f"Scan_Iter_0000_0000_Cam{cam}_ch0_CAM1_stack0000_488nm_0000000msec_0000000000msecAbs_"
        f"{x:03d}x_000y_000z_{t:04d}t"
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
FIGURE = r".*_figure\.png$"


# ---------------------------------------------------------------------------------------------
# data (DeconWrapperTest.createDataset, deterministic)
# ---------------------------------------------------------------------------------------------


def frame(seed: int, shape=IM) -> np.ndarray:
    """six blurred beads on a background of 100 (uint16, (z, y, x))"""
    rng = CounterRNG(seed, "wrapper_frame")
    nz, ny, nx = shape
    u = rng.uniform((6, 3))
    pos = np.column_stack(
        [2 + (nz - 4) * u[:, 0], 6 + (ny - 12) * u[:, 1], 6 + (nx - 12) * u[:, 2]]
    )
    im = beads(shape, pos, BLUR, 1000.0, float(BG))
    return np.floor(im + np.float32(0.5)).astype(np.uint16)


def psf_raw(sigma=(2.0, 1.5), noisy=False, seed=21) -> np.ndarray:
    """pktest.deconPSF([31 31 31], sigma); noisy: 5% deterministic noise, so that no |OTF|
    values tie at the OMW mask's threshold (a symmetric PSF's ties fall either way with the
    permissive backend's last bits)"""
    p = decon_psf((31, 31, 31), sigma)
    if noisy:
        u = CounterRNG(seed, "psf_noise").uniform(p.shape, np.float32)
        p = p * (np.float32(1) + np.float32(0.05) * u)
    return np.floor(p + np.float32(0.5)).astype(np.uint16)


def make_root(
    *,
    cams=("A",),
    n_t=1,
    sigmas=None,
    zarr=False,
    noisy=False,
    datasets=("data",),
    names=None,
    psf_names=None,
    zero_cols=False,
    existing=(),
):
    """<dataset>/<frames> (.tif, or MATLAB-layout .zarr with 16^3 chunks) and psf/PSF_Cam<c>.tif;
    names: plain file names instead of the tile names; zero_cols: the first time point's first
    10 columns zero; existing: result files there first (relative paths)"""

    def make(folder):
        folder = os.fspath(folder)
        os.makedirs(os.path.join(folder, "psf"))
        for c, cam in enumerate(cams):
            sig = (sigmas or {}).get(cam, (2.0, 1.5))
            pname = (psf_names or {}).get(cam, f"PSF_Cam{cam}")
            write_tiff(os.path.join(folder, "psf", pname + ".tif"), psf_raw(sig, noisy, 21 + c))
        seed = 1
        for ds in datasets:
            os.makedirs(os.path.join(folder, ds))
            for c, cam in enumerate(cams):
                for t in range(n_t):
                    name = names[c] if names else fsn(cam, t)
                    im = frame(seed)
                    seed += 1
                    if zero_cols and t == 0:
                        im[:, :, :10] = 0
                    if zarr:
                        write_zarr_matlab(
                            os.path.join(folder, ds, name + ".zarr"),
                            im.transpose(1, 2, 0),
                            (16, 16, 16),
                        )
                    else:
                        write_tiff(os.path.join(folder, ds, name + ".tif"), im)
        for rel in existing:
            p = os.path.join(folder, *rel.split("/"))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            write_tiff(p, frame(99))

    return make


# ---------------------------------------------------------------------------------------------
# oracle cases
# ---------------------------------------------------------------------------------------------

# in{1}: the root; in{2}: the dataset folder(s) under it; then the parameters, with the PSFs
# (and masks) relative to the root
_CODE = (
    "d = in{1}; p = in{2}; if iscell(p), p = cellfun(@(x) [d, x], p, 'UniformOutput', false); "
    "else, p = [d, p]; end; a = in(3 : end); "
    "for i = find(cellfun(@(x) ischar(x) && strcmpi(x, 'psfFullpaths'), a)), "
    "a{i + 1} = cellfun(@(x) [d, x], a{i + 1}, 'UniformOutput', false); end; "
    "XR_decon_data_wrapper(p, a{:}); out = {};"
)


def p_wrapper(d, data, *opts, backend):
    from petakit5d import matlab

    p = [d + x for x in data] if isinstance(data, (list, tuple)) else d + data
    a = list(opts)
    for i, v in enumerate(opts):
        if isinstance(v, str) and v.lower() == "psffullpaths":
            a[i + 1] = [d + x for x in a[i + 1]]
    rl.clear_otf_cache()
    with P.using(backend):
        # (MATLAB's defaults where the case leaves them out: DC2, DC3)
        matlab.XR_decon_data_wrapper(p, *a, **matlab_values(*a), fftPadding="none")
    return []


BASE = [
    "channelPatterns",
    ["CamA_ch0"],
    "psfFullpaths",
    ["psf/PSF_CamA.tif"],
    "xyPixelSize",
    XY,
    "dz",
    DZ,
    "dzPSF",
    DZ,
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
    3,
]


def wrapper_tree(single=False):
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


def wrapper_cases(
    cid,
    opts,
    *,
    root=None,
    data="data/",
    base=BASE,
    single=False,
    expect_error=False,
    py_error=None,
    backends=BACKENDS,
    device="cpu",
):
    res = []
    for be in backends:
        res.append(
            Case(
                f"{cid}.{be}",
                device=device,
                code=_CODE,
                args=[InPath("root"), data, *base, *opts],
                nargout=0,
                python=p_wrapper,
                py_kwargs={"backend": be},
                inputs={"root": Tree(root or make_root(), "root")},
                expect_error=expect_error,
                py_error=py_error,
                tree=wrapper_tree(single) if be == "permissive" else tree(ignore=[FIGURE]),
            )
        )
    return res


_OMW = ["RLMethod", "omw", "skewed", False, "deconIter", 2]
_NOISY = make_root(noisy=True)
CASES: list[Case] = []
# simplifiedWritesOutputsThatMatchTheFunction, save16bitFalseWritesSingle,
# zarrOutputMatchesTiffOutput (RL and OMW, tiff and zarr, uint16 and single)
CASES += wrapper_cases("rl.tif.uint16", [], root=make_root(n_t=2))
CASES += wrapper_cases("rl.tif.single", ["save16bit", False], single=True)
CASES += wrapper_cases(
    "rl.zarr.uint16", ["zarrFile", True, "saveZarr", True], root=make_root(zarr=True)
)
CASES += wrapper_cases(
    "rl.zarr.single",
    ["zarrFile", True, "saveZarr", True, "save16bit", False],
    root=make_root(zarr=True),
    single=True,
)
CASES += wrapper_cases("rl.tif_to_zarr", ["saveZarr", True, "blockSize", [16, 32, 8]])
# omwWritesBackProjectorFilesAndMatchesTheFunction (the symmetric PSF on the exact backend only)
CASES += wrapper_cases("omw.tif.uint16", _OMW, backends=("exact",))
CASES += wrapper_cases("omw.tif.uint16_noisy", _OMW, root=_NOISY)
CASES += wrapper_cases("omw.tif.single", [*_OMW, "save16bit", False], root=_NOISY, single=True)
CASES += wrapper_cases(
    "omw.zarr.uint16",
    [*_OMW, "zarrFile", True, "saveZarr", True],
    root=make_root(zarr=True, noisy=True),
)
CASES += wrapper_cases(
    "omw.zarr.single",
    [*_OMW, "zarrFile", True, "saveZarr", True, "save16bit", False],
    root=make_root(zarr=True, noisy=True),
    single=True,
)
# eachChannelUsesItsOwnPSFAndBackground, omwParametersArePerChannel
_TWO = make_root(cams=("A", "B"), sigmas={"B": (3.0, 2.5)}, noisy=True)
_TWO_BASE = [
    "channelPatterns",
    ["CamA_ch0", "CamB_ch0"],
    "psfFullpaths",
    ["psf/PSF_CamA.tif", "psf/PSF_CamB.tif"],
    *BASE[4:],
]
CASES += wrapper_cases("channels.rl", ["background", [100, 80]], root=_TWO, base=_TWO_BASE)
CASES += wrapper_cases(
    "channels.omw",
    [*_OMW, "wienerAlpha", [0.05, 0.005], "OTFCumThresh", [0.88, 0.9], "scaleFactor", [1, 2]],
    root=_TWO,
    base=_TWO_BASE,
)
# erodeByFirstTimePointAppliesItsMaskToAllFiles
CASES += wrapper_cases(
    "erode_by_ftp", ["edgeErosion", 2, "erodeByFTP", True], root=make_root(n_t=2, zero_cols=True)
)
CASES += wrapper_cases(
    "erosion_own", ["edgeErosion", 2, "erodeByFTP", False], root=make_root(n_t=2)
)
# two datasets, iterations per dataset
CASES += wrapper_cases(
    "datasets.iterations",
    ["deconIter", [2, 3]],
    root=make_root(datasets=("d1", "d2")),
    data=["d1/", "d2/"],
)
# the PSF resampled to the data's z step (dzPSF 0.1, dz 0.2), and psfGen off
CASES += wrapper_cases("psf.resampled", ["dzPSF", 0.1])
CASES += wrapper_cases("psf.omw_resampled", [*_OMW, "dzPSF", 0.1], root=_NOISY)
CASES += wrapper_cases("psf.gen_false", ["psfGen", False])
# deconRotateWritesTheDeskewedRotatedResult
CASES += wrapper_cases("decon_rotate", ["deconRotate", True, "deconIter", 2])
# overwrite (the folder removed first) and existing results (kept)
_EXIST = make_root(existing=("data/matlab_decon/" + fsn("A", 0) + ".tif",))
CASES += wrapper_cases("existing_kept", [], root=_EXIST)
CASES += wrapper_cases("overwrite", ["overwrite", True], root=_EXIST)
CASES += wrapper_cases("result_dir", ["resultDirName", "decon_omw", *_OMW], root=_NOISY)
# options passed on: damp factor, scale, offset, debug
CASES += wrapper_cases(
    "options",
    ["dampFactor", 1.2, "scaleFactor", 2, "deconOffset", 5, "debug", True, "saveStep", 2],
)
CASES += wrapper_cases("default_background", ["background", []])
# parameters with long decimals: their values in the files are MATLAB's after its
# function string (%.10f, %d of a non-integer, %.20f, mat2str)
_LONG = [
    "xyPixelSize",
    0.10812345678901234,
    "dz",
    0.20000000001234,
    "dzPSF",
    0.1234567890123456,
    "background",
    99.123456789,
    "dampFactor",
    1.2345678901,
    "scaleFactor",
    1.0123456789,
    "deconOffset",
    0.123456789,
    "skewAngle",
    31.123456789,
    "deconRotate",
    True,
]
CASES += wrapper_cases("long_decimals.rl", _LONG)
CASES += wrapper_cases(
    "long_decimals.omw",
    [
        *_OMW,
        *_LONG[:-2],
        "wienerAlpha",
        0.0051234567890123456789,
        "OTFCumThresh",
        0.8812345678901234567,
        "hannWinBounds",
        [0.81234567890123456, 1.0987654321098765],
    ],
    root=_NOISY,
)
# widefieldDemoSettingsWithPlainFilenames (Reverse and fixIter are not the wrapper's: ignored)
_WF = make_root(cams=("A",), names=["WF_raw"], psf_names={"A": "WF_PSF"}, noisy=True)
CASES += wrapper_cases(
    "widefield_demo",
    [
        "resultDirName",
        "matlab_decon_omw",
        "xyPixelSize",
        0.157,
        "dz",
        0.1,
        "Reverse",
        True,
        "ChannelPatterns",
        ["WF_raw"],
        "PSFFullpaths",
        ["psf/WF_PSF.tif"],
        "dzPSF",
        0.1,
        "RLmethod",
        "omw",
        "wienerAlpha",
        0.02,
        "OTFCumThresh",
        0.65,
        "skewed",
        True,
        "hannWinBounds",
        [0.8, 1.2],
        "DeconIter",
        3,
        "fixIter",
        True,
        "EdgeErosion",
        0,
        "Save16bit",
        True,
        "cpusPerTask",
        4,
    ],
    root=_WF,
)
# GPU jobs in local mode on an A100 (R04's GPU path gives MATLAB's gpuArray bits there)
CASES += wrapper_cases("gpu.rl", ["GPUJob", True], root=make_root(n_t=2), device="gpu:A100")
CASES += wrapper_cases("gpu.omw", [*_OMW, "GPUJob", True], root=_NOISY, device="gpu:A100")
# errors
CASES += wrapper_cases(
    "error.missing_psf",
    ["psfFullpaths", ["psf/none.tif"]],
    expect_error=True,
    py_error=DeconDatasetError,
)


def _gpu_name() -> str:
    from petakit5d.gpu.device import select_device

    return select_device().name


def _check(case, tmp_path):
    if case.device.startswith("gpu:"):
        name = _gpu_name()
        if case.device[4:].lower() not in name.lower():
            pytest.skip(f"the reference is MATLAB's on a {case.device[4:]}; this GPU is a {name}")
    if case.id.endswith(".exact"):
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
# the function string: MATLAB's rounding in transit
# ---------------------------------------------------------------------------------------------

# MATLAB R2024b's function strings (probe p1_funcstr at the oracle commit) of three value sets
_PROBE_BASE = {
    "frame": "/w/data/a.tif",
    "decon_path": "/w/data/matlab_decon/",
    "psf": "/w/psf/p.tif",
    "erode_mask": "",
    "save_maskfile": False,
    "rotate": False,
    "rl_method": "omw",
    "save_step": 5,
    "psf_gen": True,
    "save_zarr": False,
    "parse_cluster": False,
    "parse_parfor": False,
    "gpu_job": False,
    "save_16bit": True,
    "large_file": False,
    "large_method": "inmemory",
    "batch_size": "[1024,1024,1024]",
    "block_size": "[256,256,256]",
    "mask_fullpaths": "{''}",
    "uuid": "u",
    "cpus_per_task": 2,
    "mcc_mode": False,
    "config_file": "",
    "gpu_config_file": "",
    "debug": False,
    "flip_zstack": False,
}
_TAIL = (
    "'saveStep',5,'psfGen',true,'saveZarr',false,'parseCluster',false,'parseParfor',false,"
    "'GPUJob',false,'save16bit',true,'largeFile',false,'largeMethod','inmemory','batchSize',"
    "[1024,1024,1024],'blockSize',[256,256,256],"
)
_END = (
    "'maskFullpaths',{''},'uuid','u','cpusPerTask',2,'mccMode',false,'configFile','',"
    "'GPUConfigFile','')"
)
_HEAD = "XR_RLdeconFrame3D('/w/data/a.tif',"
_MID = "'/w/data/matlab_decon/','PSFfile','/w/psf/p.tif','dzPSF',"
PROBE_STRINGS = [
    (
        {
            "xy_pixel_size": 0.108,
            "dz": 0.3,
            "dz_psf": 0.3,
            "background": 100,
            "skew_angle": 32.45,
            "edge_erosion": 0,
            "decon_iter": 15,
            "wiener_alpha": 0.005,
            "otf_cum_thresh": 0.9,
            "hann_win_bounds": (0.8, 1),
            "skewed": None,
            "damp_factor": 1,
            "scale_factor": 1,
            "decon_offset": 0,
        },
        _HEAD + "0.1080000000,0.3000000000," + _MID + "0.3000000000,'background',[100],"
        "'skewAngle',3.245000e+01,'flipZstack',false,'edgeErosion',0,'ErodeMaskfile','',"
        "'SaveMaskfile',false,'Rotate',false,'deconIter',15,'RLMethod','omw','wienerAlpha',"
        "0.00500000000000000010,'OTFCumThresh',0.90000000000000002220,'hannWinBounds',[0.8,1],"
        "'skewed',[],'debug',false,"
        + _TAIL
        + "'dampFactor',1,'scaleFactor',[1],'deconOffset',0,"
        + _END,
    ),
    (
        {
            "xy_pixel_size": 0.10812345678901234,
            "dz": 0.20000000001234,
            "dz_psf": 0.123456789012345,
            "background": 99.123456789,
            "skew_angle": -32.4512345678,
            "edge_erosion": 2.5,
            "decon_iter": 3,
            "wiener_alpha": 0.00123456789012345678,
            "otf_cum_thresh": 0.87654321098765432,
            "hann_win_bounds": (0.81234567890123456, 1.2),
            "skewed": True,
            "damp_factor": 1.2345678901,
            "scale_factor": 2.5,
            "decon_offset": 0.123456789,
        },
        _HEAD + "0.1081234568,0.2000000000," + _MID + "0.1234567890,'background',"
        "[9.912346e+01],'skewAngle',-3.245123e+01,'flipZstack',false,'edgeErosion',2.500000e+00,"
        "'ErodeMaskfile','','SaveMaskfile',false,'Rotate',false,'deconIter',3,'RLMethod','omw',"
        "'wienerAlpha',0.00123456789012345671,'OTFCumThresh',0.87654321098765430875,"
        "'hannWinBounds',[0.812345678901235,1.2],'skewed',[true],'debug',false,"
        + _TAIL
        + "'dampFactor',1.234568e+00,'scaleFactor',[2.500000e+00],'deconOffset',1.234568e-01,"
        + _END,
    ),
    (
        {
            "xy_pixel_size": 1e-7,
            "dz": 12345.678901234567,
            "dz_psf": 1e20,
            "background": 1e30,
            "skew_angle": 1e300,
            "edge_erosion": 1e-300,
            "decon_iter": 2**60,
            "wiener_alpha": 1e-25,
            "otf_cum_thresh": 1 / 3,
            "hann_win_bounds": (1 / 3, 2 / 3),
            "skewed": False,
            "damp_factor": -0.5,
            "scale_factor": math.inf,
            "decon_offset": math.nan,
        },
        _HEAD + "0.0000001000,12345.6789012346," + _MID + "100000000000000000000.0000000000,"
        "'background',[1.000000e+30],'skewAngle',1.000000e+300,'flipZstack',false,'edgeErosion',"
        "1.000000e-300,'ErodeMaskfile','','SaveMaskfile',false,'Rotate',false,'deconIter',"
        "1152921504606846976,'RLMethod','omw','wienerAlpha',0.00000000000000000000,"
        "'OTFCumThresh',0.33333333333333331483,'hannWinBounds',[0.333333333333333,"
        "0.666666666666667],'skewed',[false],'debug',false," + _TAIL + "'dampFactor',"
        "-5.000000e-01,'scaleFactor',[Inf],'deconOffset',NaN," + _END,
    ),
]


@pytest.mark.parametrize("i", range(len(PROBE_STRINGS)))
def test_function_string_is_matlabs(i):
    values, expected = PROBE_STRINGS[i]
    v = dict(_PROBE_BASE, **values)
    v["hann_win_bounds"] = D._hann_text(v["hann_win_bounds"])
    assert D.frame_task_string(v) == expected


def test_long_decimals_reach_the_file_rounded_as_in_matlab():
    """the values decon_file gets are those of MATLAB's evaluation of the string"""
    kw = D.frame_task(PROBE_STRINGS[1][1]).kwargs
    assert kw["frame_fullpaths"] == "/w/data/a.tif"
    assert kw["xy_pixel_size"] == 0.1081234568 and kw["dz"] == 0.2
    assert kw["dz_psf"] == 0.123456789
    assert kw["background"] == 99.12346 and kw["skew_angle"] == -32.45123
    assert kw["edge_erosion"] == 2.5 and kw["decon_iter"] == 3
    assert kw["wiener_alpha"] == 0.00123456789012345671
    assert kw["otf_cum_thresh"] == 0.87654321098765430875
    assert kw["hann_win_bounds"] == [0.812345678901235, 1.2]
    assert kw["damp_factor"] == 1.234568 and kw["scale_factor"] == 2.5
    assert kw["decon_offset"] == 0.1234568
    assert kw["skewed"] is True and kw["mask_fullpaths"] == [""]
    # batchSize and blockSize come back as (z, y, x)
    assert kw["batch_size"] == [1024, 1024, 1024] and kw["block_size"] == [256, 256, 256]
    kw = D.frame_task(PROBE_STRINGS[2][1]).kwargs
    # (an alpha below 1e-20 reaches the file as 0)
    assert kw["wiener_alpha"] == 0 and kw["skewed"] is False and kw["decon_offset"] != 0
    assert D.frame_task(PROBE_STRINGS[0][1]).kwargs["skewed"] is None


def test_sizes_reach_the_file_in_their_axes():
    v = dict(_PROBE_BASE, **PROBE_STRINGS[0][0])
    v["hann_win_bounds"] = D._hann_text(v["hann_win_bounds"])
    v["batch_size"] = D._mat2str_commas(D._size_matlab((16, 64, 32)))
    v["block_size"] = D._mat2str_commas(D._size_matlab((8, 32, 16)))
    s = D.frame_task_string(v)
    assert "'batchSize',[64,32,16],'blockSize',[32,16,8]" in s
    kw = D.frame_task(s).kwargs
    assert kw["batch_size"] == [16, 64, 32] and kw["block_size"] == [8, 32, 16]


def test_a_vector_where_matlab_formats_one_number_raises():
    v = dict(_PROBE_BASE, **PROBE_STRINGS[0][0])
    v["hann_win_bounds"] = D._hann_text(v["hann_win_bounds"])
    v["xy_pixel_size"] = (0.108, 0.5)
    with pytest.raises(D.DeconDatasetError, match="shift"):
        D.frame_task_string(v)


def test_several_files_in_one_string():
    s = "XR_RLdeconFrame3D({'/w/a.tif','/w/b.tif'}" + PROBE_STRINGS[0][1][len(_HEAD) - 1 :]
    assert D.frame_task(s).kwargs["frame_fullpaths"] == ["/w/a.tif", "/w/b.tif"]


# ---------------------------------------------------------------------------------------------
# DeconWrapperTest in intent: local mode
# ---------------------------------------------------------------------------------------------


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


class DS:
    """a dataset made by make_root in a folder"""

    def __init__(self, root: Path, cams=("A",), n_t=1, **kw):
        self.root = root
        make_root(cams=cams, n_t=n_t, **kw)(root)
        self.data = str(root / "data") + "/"
        self.cams = cams
        self.channels = [f"Cam{c}_ch0" for c in cams]
        self.psfs = [str(root / "psf" / f"PSF_Cam{c}.tif") for c in cams]
        self.fsns = [fsn(c, t) for c in cams for t in range(n_t)]
        ext = ".zarr" if kw.get("zarr") else ".tif"
        self.raws = [self.data + f + ext for f in self.fsns]

    def out(self, name, folder="matlab_decon", ext=".tif"):
        return f"{self.data}{folder}/{name}{ext}"


def run_wrapper(d: DS, **kw):
    args = {
        "channel_patterns": d.channels,
        "psf_fullpaths": d.psfs,
        "xy_pixel_size": XY,
        "dz": DZ,
        "dz_psf": DZ,
        "background": BG,
        "edge_erosion": 0,
        "save_16bit": True,
        "parse_cluster": False,
        "gpu_job": False,
    }
    args.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        D.decon_dataset([d.data], **args)


def _read(p):
    from petakit5d.io import read_tiff, read_zarr

    p = str(p)
    return read_zarr(p) if p.rstrip("/").endswith(".zarr") else read_tiff(p)


def _norm(psf):
    from petakit5d.kernels import decon as K

    p = np.asarray(psf, np.float32)
    return (p / np.float64(K.sum_double(p))).astype(np.float32)


def test_simplified_writes_outputs_that_match_the_function(tmp_path):
    d = DS(tmp_path)
    run_wrapper(d, rl_method="simplified", decon_iter=5)
    out = _read(d.out(d.fsns[0]))
    assert out.dtype == np.uint16 and out.shape == IM
    dp = d.data + "matlab_decon/"
    np.testing.assert_array_equal(_read(dp + f"MIPs/{d.fsns[0]}_MIP_z.tif"), out.max(axis=0))
    psf = _read(dp + "psfgen/PSF_CamA_simplified.tif")
    assert os.path.isfile(dp + "parameters.mat")
    params = json.loads(Path(dp + "parameters.json").read_text())
    assert params["RLMethod"] == "simplified"
    rl.clear_otf_cache()
    exp = rl.decon_lucy(_read(d.raws[0]), _norm(psf), 5, background=BG, use_gpu=False).decon
    np.testing.assert_array_equal(out, exp)


def test_omw_writes_back_projector_files_and_matches_the_function(tmp_path):
    d = DS(tmp_path)
    run_wrapper(
        d, rl_method="omw", decon_iter=2, wiener_alpha=0.005, otf_cum_thresh=0.9, skewed=False
    )
    pg = d.data + "matlab_decon/psfgen/PSF_CamA"
    bp = pg + "_back_projector_alpha_0.005000_otf_cum_thresh_0.900000.tif"
    for f in (pg + "_omw.tif", bp, pg + "_OTF.tif", pg + "_OTF_mask_otf_cum_thresh_0.900000.tif"):
        assert os.path.isfile(f), f
    rl.clear_otf_cache()
    exp = rl.decon_lucy_omw(
        _read(d.raws[0]), _norm(_read(pg + "_omw.tif")), _read(bp), 2, background=BG, use_gpu=False
    ).decon
    np.testing.assert_array_equal(_read(d.out(d.fsns[0])), exp)


def test_decon_rotate_writes_the_deskewed_rotated_result(tmp_path):
    from petakit5d.deskew_rotate import deskew_rotate_volume
    from petakit5d.kernels import ops

    d = DS(tmp_path)
    run_wrapper(d, decon_iter=2, decon_rotate=True)
    decon = _read(d.out(d.fsns[0]))
    exp = ops.convert(
        deskew_rotate_volume(decon, 32.45, DZ, XY, reverse=True, crop=True, save_16bit=True),
        "uint16",
    )
    dp = d.data + "matlab_decon/DSR/"
    np.testing.assert_array_equal(_read(dp + d.fsns[0] + ".tif"), exp)
    np.testing.assert_array_equal(_read(dp + f"MIPs/{d.fsns[0]}_MIP_z.tif"), exp.max(axis=0))


def test_save16bit_false_writes_single(tmp_path):
    d = DS(tmp_path)
    run_wrapper(d, rl_method="simplified", decon_iter=3, save_16bit=False)
    out = _read(d.out(d.fsns[0]))
    assert out.dtype == np.float32
    psf = _read(d.data + "matlab_decon/psfgen/PSF_CamA_simplified.tif")
    rl.clear_otf_cache()
    exp = rl.decon_lucy(
        _read(d.raws[0]), _norm(psf), 3, background=BG, use_gpu=False, save_16bit=False
    ).decon
    np.testing.assert_array_equal(out, exp)


def test_zarr_output_matches_tiff_output(tmp_path):
    d = DS(tmp_path)
    run_wrapper(d, decon_iter=3, result_dir_name="decon_tif")
    run_wrapper(d, decon_iter=3, result_dir_name="decon_zarr", save_zarr=True)
    np.testing.assert_array_equal(
        _read(d.out(d.fsns[0], "decon_zarr", ".zarr")), _read(d.out(d.fsns[0], "decon_tif"))
    )


def test_each_channel_uses_its_own_psf_and_background(tmp_path):
    d = DS(tmp_path, cams=("A", "B"), sigmas={"B": (3.0, 2.5)})
    bg = [100, 80]
    run_wrapper(d, rl_method="simplified", decon_iter=3, background=bg)
    for c, cam in enumerate(d.cams):
        psf = _read(d.data + f"matlab_decon/psfgen/PSF_Cam{cam}_simplified.tif")
        rl.clear_otf_cache()
        exp = rl.decon_lucy(_read(d.raws[c]), _norm(psf), 3, background=bg[c], use_gpu=False).decon
        np.testing.assert_array_equal(_read(d.out(d.fsns[c])), exp, err_msg=f"channel {cam}")


def test_omw_parameters_are_per_channel(tmp_path):
    d = DS(tmp_path, cams=("A", "B"))
    run_wrapper(
        d, rl_method="omw", decon_iter=1, wiener_alpha=[0.05, 0.005], otf_cum_thresh=[0.88, 0.9],
        skewed=False,
    )  # fmt: skip
    pg = d.data + "matlab_decon/psfgen/"
    assert os.path.isfile(pg + "PSF_CamA_back_projector_alpha_0.050000_otf_cum_thresh_0.880000.tif")
    assert os.path.isfile(pg + "PSF_CamB_back_projector_alpha_0.005000_otf_cum_thresh_0.900000.tif")


def test_erode_by_first_time_point_applies_its_mask_to_all_files(tmp_path):
    from petakit5d.decon.erosion import decon_mask_edge_erosion

    d = DS(tmp_path, n_t=2, zero_cols=True)
    e = 2
    run_wrapper(d, decon_iter=3, edge_erosion=e, erode_by_ftp=True)
    mask = _read(d.data + f"matlab_decon/Masks/{d.fsns[0]}_eroded.zarr") > 0
    np.testing.assert_array_equal(mask, decon_mask_edge_erosion(_read(d.raws[0]) > 0, e))
    for t in range(2):
        out = _read(d.out(d.fsns[t]))
        assert np.count_nonzero(out[~mask]) == 0, f"time point {t}"
        assert np.count_nonzero(out[mask]) > 0


@POSIX
@pytest.mark.parametrize("when", ["job", "look"])
def test_a_job_whose_mask_is_gone_is_tried_again(tmp_path, fake_slurm, monkeypatch, capsys, when):
    """(parity row DC12) another call removes the mask as the second file's job starts, or between
    the run's look for it and its reading: the job fails, the first file's job makes the mask
    again, and the result is that of a run left alone. It was eroded by its own edges"""
    from petakit5d import io
    from petakit5d.jobs import tasks

    kw = {"decon_iter": 2, "edge_erosion": 3, "max_trial_num": 3}
    ref, d = (DS(tmp_path / x, n_t=2, zero_cols=True) for x in ("ref", "d"))
    for x in (ref, d):
        # (the second file's empty columns are others)
        write_tiff(x.raws[1], np.roll(_read(x.raws[1]), 5, axis=2))
    run_wrapper(ref, **kw)
    mask, removed, ran = d.data + f"matlab_decon/Masks/{d.fsns[0]}_eroded.zarr", [], []

    def remove():
        if not removed:
            removed.append(mask)
            shutil.rmtree(mask)

    def submit(task, job_id, task_id, *, output=None, **kws):
        r = task.record()
        ran.append(r["kwargs"]["save_maskfile"])
        if when == "job" and not ran[-1]:
            remove()
        try:
            tasks.run_record(r)
        except Exception as e:  # (a failed job)
            print(f"the job failed: {e}")
        return 1000 + len(ran), -1, 1

    monkeypatch.setattr(single, "submit_single_job", submit)
    monkeypatch.setattr(single, "check_single_job_status", lambda *a, **k: -1)
    monkeypatch.setattr(single, "job_states", lambda ids, *a, **k: [-1] * len(ids))
    monkeypatch.setattr(jfiles, "_pause", lambda t: None)
    if when == "look":
        real = io.get_image_size

        def size(fn, *a, **k):
            if os.path.normpath(fn) == os.path.normpath(mask):
                remove()
            return real(fn, *a, **k)

        monkeypatch.setattr(io, "get_image_size", size)
    cluster(d, **kw)
    assert removed and ran == ([True, False, True, False] if when == "job" else [True, True, False])
    assert ("the job failed" in capsys.readouterr().out) == (when == "job")
    for a, b in zip(ref.fsns, d.fsns, strict=True):
        np.testing.assert_array_equal(_read(d.out(b)), _read(ref.out(a)))


def test_a_mask_of_another_size_is_not_used(tmp_path):
    """(the first time point is narrower) MATLAB's warning, and the file's own erosion"""
    d = DS(tmp_path, n_t=2)
    write_tiff(d.raws[0], _read(d.raws[0])[:, :, :-4])
    with pytest.warns(
        UserWarning,
        match=r"image size \[48 44 32\] does not match the defined mask size \[48 40 32\]",
    ):
        D.decon_dataset(
            [d.data], channel_patterns=d.channels, psf_fullpaths=d.psfs, xy_pixel_size=XY, dz=DZ,
            dz_psf=DZ, background=BG, edge_erosion=2, parse_cluster=False, decon_iter=2,
            gpu_job=False,
        )  # fmt: skip
    assert os.path.isfile(d.out(d.fsns[1]))


def files_of(path) -> dict[str, tuple[int, int, bytes]]:
    """a file, or the files of a folder: inode, time and content"""
    path = Path(path)
    fs = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    return {
        str(p.relative_to(path)): (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes())
        for p in fs
    }


@pytest.fixture
def jobs_run_here(monkeypatch):
    """cluster mode whose jobs run in this process when they are submitted; their task records"""
    from petakit5d.jobs import tasks

    ran: list[dict] = []

    def submit(task, job_id, task_id, *, output=None, **kw):
        ran.append(task.record())
        tasks.run_record(task.record())
        return 1000 + len(ran), -1, 1

    monkeypatch.setattr(single, "submit_single_job", submit)
    monkeypatch.setattr(single, "check_single_job_status", lambda *a, **kw: -1)
    monkeypatch.setattr(single, "job_states", lambda ids, *a, **kw: [-1] * len(ids))
    return ran


@POSIX
@pytest.mark.parametrize("ext", [".tif", ".zarr"])
@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("mode", ["local", "jobs", "gpu_jobs"])
def test_a_finished_first_time_point_without_its_mask_is_kept_and_gets_the_same_mask(
    tmp_path, fake_slurm, monkeypatch, mode, direct, ext, request
):
    """(parity row DC9) the result was deleted and made again to save the mask; now a job makes
    only the mask, the same voxel for voxel (files and all) as the one of a full decon"""
    monkeypatch.setattr(D, "DIRECT_GPU_JOBS", direct)
    kw = {"decon_iter": 2, "save_zarr": ext == ".zarr", "edge_erosion": 3, "flip_zstack": True}
    kw["zarr_file"] = ext == ".zarr"
    full, d = (DS(tmp_path / x, n_t=1 + (x == "d"), zero_cols=True, zarr=ext == ".zarr")
               for x in ("full", "d"))  # fmt: skip
    run_wrapper(full, **kw)
    first = Path(d.out(d.fsns[0], ext=ext))
    run_wrapper(d, **{**kw, "edge_erosion": 0})
    if ext == ".tif":
        os.remove(d.out(d.fsns[1]))
    else:
        shutil.rmtree(d.out(d.fsns[1], ext=ext))
    before = files_of(first)
    watch_rounds(monkeypatch)
    if mode == "local":
        run_wrapper(d, **kw)
    else:
        ran = request.getfixturevalue("jobs_run_here")
        if mode == "gpu_jobs":
            # (the mask's job uses no GPU; the second file's, which would, is not run here)
            from petakit5d.jobs import tasks

            real = tasks.run_record
            keep = d.out(d.fsns[1], ext=ext)
            monkeypatch.setattr(
                tasks,
                "run_record",
                lambda r: real(r) if r["kwargs"]["save_maskfile"] else os.makedirs(keep),
            )
        cluster(d, gpu_job=mode == "gpu_jobs", **kw)
        assert len(ran) == 2 and ran[0]["kwargs"]["gpu_job"] == (mode == "gpu_jobs")
    assert files_of(first) == before, "the finished result was made again"
    masks = [f"{x.data}matlab_decon/Masks/{x.fsns[0]}_eroded.zarr" for x in (full, d)]
    got, want = _read(masks[1]), _read(masks[0])
    assert got.dtype == want.dtype and got.any() and not got.all()
    np.testing.assert_array_equal(got, want)
    a, b = ({k: v[2] for k, v in files_of(m).items()} for m in masks)
    assert a == b
    assert os.path.exists(d.out(d.fsns[1], ext=ext))
    if mode == "local":
        out = _read(d.out(d.fsns[1], ext=ext))
        assert out[want > 0].any() and not out[want == 0].any()


@pytest.mark.parametrize("record", ["last_call", "none", "stopped_call"])
def test_a_first_result_kept_without_its_mask_is_named(tmp_path, monkeypatch, capsys, record):
    """(parity row DC9) made without erosion, it keeps its edges; the last call's record doesn't
    always tell (DC6's warning). Removed, it is made again with the mask"""
    d = DS(tmp_path, n_t=2, zero_cols=True)
    run_wrapper(d, decon_iter=2)
    os.remove(d.out(d.fsns[1]))
    if record == "none":
        for p in Path(d.data + "matlab_decon").glob("parameters.*"):
            p.unlink()
    elif record == "stopped_call":
        with monkeypatch.context() as m:
            m.setattr(D._Loop, "run", lambda self, s: None)
            run_wrapper(d, decon_iter=2, edge_erosion=3)
    said = f"{d.fsns[0]}.tif is there without its mask"
    capsys.readouterr()
    run_wrapper(d, decon_iter=2, edge_erosion=3)
    assert capsys.readouterr().out.count(said) == 1
    mask = _read(d.data + f"matlab_decon/Masks/{d.fsns[0]}_eroded.zarr") > 0
    assert _read(d.out(d.fsns[0]))[~mask].any()
    os.remove(d.out(d.fsns[0]))
    run_wrapper(d, decon_iter=2, edge_erosion=3)
    assert not _read(d.out(d.fsns[0]))[~mask].any() and said not in capsys.readouterr().out


@POSIX
@pytest.mark.parametrize("what", ["fails", "raw_goes"])
def test_a_finished_first_result_outlives_a_failed_try_for_its_mask(
    tmp_path, fake_slurm, pauses, monkeypatch, capsys, what
):
    """(parity row DC9) the job for the mask fails, or the raw file goes while it is queued: the
    result was deleted before, and lost"""
    d = DS(tmp_path, n_t=2)
    run_wrapper(d, decon_iter=2)
    os.remove(d.out(d.fsns[1]))
    before = files_of(d.out(d.fsns[0]))

    def hook(n):
        if what == "raw_goes" and n == 1:
            os.remove(d.raws[0])

    waits = watch_rounds(monkeypatch, hook)
    cluster(d, edge_erosion=2, max_trial_num=2)
    assert files_of(d.out(d.fsns[0])) == before and len(waits) < 60
    said = capsys.readouterr()
    why = "the file is not there any more" if what == "raw_goes" else no_mask(2)
    lost_mask(said.err, d, why)
    assert f"The deconvolution ends: 1 result not made: {d.fsns[1]}" in said.out


@POSIX
def test_a_failed_mask_of_a_kept_result_is_told(tmp_path, fake_slurm, pauses, monkeypatch, capsys):
    """(parity row DC9) no other file waits for the mask, whose jobs fail: "All output files (1 / 1)
    are finished!" was printed, and pk5d ended with 0"""
    from petakit5d.pipeline import datasets

    d = DS(tmp_path, n_t=1)
    run_wrapper(d, decon_iter=2)
    before = files_of(d.out(d.fsns[0]))
    capsys.readouterr()
    watch_rounds(monkeypatch)
    failed = datasets.failed_calls()
    cluster(d, edge_erosion=2, max_trial_num=2)
    assert fake_slurm.call_count("sbatch") == 2 and files_of(d.out(d.fsns[0])) == before
    said = capsys.readouterr().out
    assert "All output files" not in said
    assert "All deconvolved files (1 / 1) are there, but not every mask" in said
    assert f"The deconvolution ends: 1 result not made: {d.fsns[0]}_eroded" in said
    assert datasets.failed_calls() == failed + 1


@pytest.mark.parametrize(
    "mode",
    ["local", pytest.param("filled", id="edge_fill"), pytest.param("cluster", marks=POSIX)],
)
def test_a_finished_file_in_blocks_lacks_no_mask(tmp_path, monkeypatch, capsys, request, mode):
    """(parity row DC9) a file that is too large for one piece is deconvolved in blocks, which makes
    no mask: the same call again ended with "1 result not made" and pk5d with 1"""
    from petakit5d.pipeline import datasets

    d = DS(tmp_path, n_t=1)
    kw = {"decon_iter": 2, "edge_erosion": 2, "large_method": "inmemory"}
    if mode == "filled":
        # (only with the filled edges' pads is it too large)
        kw["edge_fill"] = "mean"
        monkeypatch.setattr(edges, "one_piece_memory", lambda *a, **k: 1e6)
    else:
        monkeypatch.setattr(DF, "_mem_required", lambda size: 1e6)
    if mode == "cluster":
        request.getfixturevalue("fake_slurm")
        request.getfixturevalue("jobs_run_here")
    watch_rounds(monkeypatch)
    failed = datasets.failed_calls()
    for _ in range(2):
        (cluster if mode == "cluster" else run_wrapper)(d, **kw)
        assert os.path.exists(d.out(d.fsns[0]))
        assert not os.path.exists(d.data + f"matlab_decon/Masks/{d.fsns[0]}_eroded.zarr")
        assert "All output files (1 / 1) are finished!" in capsys.readouterr().out
    assert datasets.failed_calls() == failed


@POSIX
def test_the_run_waits_for_the_last_job_that_makes_only_the_mask(
    tmp_path, fake_slurm, pauses, monkeypatch
):
    """also where no other file waits for the mask; the job's output is the mask, not the result"""
    d = DS(tmp_path, n_t=1)
    run_wrapper(d, decon_iter=2)
    mask = d.data + f"matlab_decon/Masks/{d.fsns[0]}_eroded.zarr"
    fake_slurm.set_job_states("1000_1", ["R"] * 30 + ["done"])
    groups = []

    def wait(g, t):
        groups.append(g)
        assert len(groups) < 30, "the call still runs"
        if len(groups) == 5:
            os.makedirs(mask)

    monkeypatch.setattr(jfiles, "wait_for_files", wait)
    cluster(d, edge_erosion=2, max_trial_num=1)
    assert fake_slurm.call_count("sbatch") == 1 and len(groups) == 5
    assert all(g == [[os.path.normpath(mask)]] for g in
               ([[os.path.normpath(p) for p in x] for x in g] for g in groups))  # fmt: skip


@POSIX
def test_the_run_waits_for_the_mask_s_job_when_the_raw_file_goes(
    tmp_path, fake_slurm, pauses, monkeypatch
):
    """the job has read the file, and still makes the mask"""
    d = DS(tmp_path, n_t=1)
    run_wrapper(d, decon_iter=2)
    fake_slurm.set_job_states("1000_1", ["R"] * 60 + ["done"])

    def hook(n):
        if n == 1:
            os.remove(d.raws[0])
        elif n == 5:
            os.makedirs(d.data + f"matlab_decon/Masks/{d.fsns[0]}_eroded.zarr")

    waits = watch_rounds(monkeypatch, hook)
    cluster(d, edge_erosion=2)
    assert len(waits) == 5 and os.path.isfile(d.out(d.fsns[0]))


def test_a_local_run_that_makes_only_the_mask_doesn_t_wait(tmp_path, monkeypatch):
    d = DS(tmp_path, n_t=1)
    run_wrapper(d, decon_iter=2)
    waits = watch_rounds(monkeypatch)
    run_wrapper(d, decon_iter=2, edge_erosion=2)
    assert waits == []
    assert os.path.isdir(d.data + f"matlab_decon/Masks/{d.fsns[0]}_eroded.zarr")


def test_a_mask_that_another_local_process_makes_is_waited_for(tmp_path, monkeypatch):
    from petakit5d.jobs import tasks

    d = DS(tmp_path, n_t=1)
    run_wrapper(d, decon_iter=2)
    marker = Path(d.out(d.fsns[0], ext=".tmp"))
    marker.touch()
    mask = d.data + f"matlab_decon/Masks/{d.fsns[0]}_eroded.zarr"
    waits = watch_rounds(monkeypatch, lambda n: n == 3 and os.makedirs(mask))
    monkeypatch.setattr(tasks, "run_record", lambda r: pytest.fail("made here too"))
    run_wrapper(d, edge_erosion=2)
    assert len(waits) == 3 and marker.exists()


def stopped_run(d: DS, **kw) -> Path:
    """a run whose first file made its mask but no result (it was stopped); the mask"""
    run_wrapper(d, decon_iter=2, **kw)
    for f in d.fsns:
        os.remove(d.out(f))
    return Path(d.data + f"matlab_decon/Masks/{d.fsns[0]}_eroded.zarr")


@POSIX
def test_a_restart_with_another_erosion_waits_for_its_own_mask(tmp_path, fake_slurm, monkeypatch):
    """in cluster mode the second file's job started at once, with the mask of the erosion before"""
    from petakit5d.io import write_zarr

    d = DS(tmp_path, n_t=2)
    mask = stopped_run(d, edge_erosion=2)
    fake_slurm.set_job_states("1000_1", ["R"] * 6 + ["done"], [])
    fake_slurm.set_job_states("1001_2", ["R", "done"], [d.out(d.fsns[1])])
    calls = []

    def hook(n):
        calls.append(fake_slurm.call_count("sbatch"))
        if n == 1:
            assert not mask.exists() and os.listdir(mask.parent) == []
        if n == 5:
            write_zarr(np.ones(IM, np.uint8), str(mask))
            Path(d.out(d.fsns[0])).touch()

    watch_rounds(monkeypatch, hook)
    cluster(d, edge_erosion=4)
    assert calls[:5] == [1] * 5 and calls[-1] == 2


@POSIX
def test_a_local_restart_with_another_erosion_uses_its_own_mask(tmp_path, monkeypatch):
    """the first file is another process's for two rounds: the second file, made meanwhile, got the
    mask of the erosion before"""
    from petakit5d.decon.erosion import decon_mask_edge_erosion

    d = DS(tmp_path, n_t=2, zero_cols=True)
    stopped_run(d, edge_erosion=2)
    marker = Path(d.out(d.fsns[0])[:-4] + ".tmp")
    marker.touch()
    watch_rounds(monkeypatch, lambda n: n == 2 and marker.unlink())
    run_wrapper(d, decon_iter=2, edge_erosion=6)
    new = decon_mask_edge_erosion(_read(d.raws[0]) > 0, 6)
    for t in range(2):
        out = _read(d.out(d.fsns[t]))
        assert np.count_nonzero(out[~new]) == 0 and np.count_nonzero(out[new]) > 0, t


@pytest.mark.parametrize(
    ("case", "kept"),
    [("same", True), ("other", False), ("flip", False), ("no_record", False),
     ("unreadable", False), ("raw_changed", False), ("result_there", True),
     ("no_erosion_between", False), ("other_ftp", False), ("another_first_file", True),
     ("link", False), ("no_ftp", False), ("other_channel_last", False), ("raw_copied", False)],
)  # fmt: skip
def test_which_masks_of_a_stopped_run_are_kept(tmp_path, monkeypatch, capsys, case, kept):
    d = DS(tmp_path, n_t=2)
    mask = stopped_run(d, edge_erosion=2)
    record = Path(d.data + "matlab_decon/parameters.json")
    if case == "link":
        os.rename(mask, tmp_path / "elsewhere.zarr")
        mask.symlink_to(tmp_path / "elsewhere.zarr")
    ident = os.stat(mask).st_ino
    monkeypatch.setattr(D._Loop, "run", lambda self, s: None)
    monkeypatch.setattr(D, "PARAMETER_PAUSE", 0)
    kw = {"edge_erosion": 2}
    if case in ("other", "result_there", "link", "no_ftp"):
        kw = {"edge_erosion": 4, "erode_by_ftp": case != "no_ftp"}
    if case == "result_there":
        Path(d.out(d.fsns[0])).touch()
    elif case == "flip":
        kw["flip_zstack"] = True
    elif case == "no_record":
        record.unlink()
    elif case == "unreadable":
        record.write_text(record.read_text()[:40])
    elif case == "raw_changed":
        time.sleep(0.05)
        write_tiff(d.raws[0], _read(d.raws[0])[::-1])
    elif case == "raw_copied":
        # (another file with a time from before the mask, as a copy keeps it)
        time.sleep(0.05)
        write_tiff(d.raws[0], _read(d.raws[0])[::-1])
        os.utime(d.raws[0], (1e9, 1e9))
    elif case == "no_erosion_between":
        run_wrapper(d, edge_erosion=0)
        assert mask.exists()
    elif case == "other_ftp":
        run_wrapper(d, edge_erosion=4, erode_by_ftp=False)
        kw = {"edge_erosion": 4}
    elif case == "another_first_file":
        # (a call for another channel, whose first file is another one)
        for f in (d.raws[1], d.raws[1].replace("CamA_ch0", "CamB_ch0")):
            assert "CamA_ch0" in d.raws[1]
            write_tiff(f, _read(d.raws[1]))
        kw = {"edge_erosion": 4, "channel_patterns": ["CamB_ch0"]}
    elif case == "other_channel_last":
        # (each channel has its own call, both stopped and started again with another erosion)
        write_tiff(d.raws[1].replace("CamA_ch0", "CamB_ch0"), _read(d.raws[1]))
        run_wrapper(d, edge_erosion=4, channel_patterns=["CamB_ch0"])
        assert mask.exists()
        kw = {"edge_erosion": 4}
    capsys.readouterr()
    run_wrapper(d, **kw)
    assert mask.exists() == kept and (not kept or os.stat(mask).st_ino == ident)
    assert os.listdir(mask.parent) == ([mask.name] if kept else [])
    if case != "other_ftp":
        said = capsys.readouterr().out
        assert ("_eroded.zarr is removed" in said) != kept
        assert ("made again with its file" in said) == (not kept and case != "no_ftp")
    if case == "link":
        assert _read(str(tmp_path / "elsewhere.zarr")).shape == IM, "only the link goes"


def test_a_call_killed_before_it_removed_the_older_mask_has_not_recorded_its_settings(
    tmp_path, monkeypatch
):
    """else the next call would take the mask for one of the same settings"""
    d = DS(tmp_path, n_t=2)
    mask = stopped_run(d, edge_erosion=2)
    monkeypatch.setattr(D._Loop, "run", lambda self, s: None)

    def killed(*a):
        raise KeyboardInterrupt

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(D, "_remove_older_mask", killed)
        run_wrapper(d, edge_erosion=4)
    assert mask.exists()
    run_wrapper(d, edge_erosion=4)
    assert not mask.exists()


@pytest.mark.parametrize("late", [False, True])
def test_a_mask_that_another_process_of_the_call_just_made_is_kept(tmp_path, monkeypatch, late):
    """two processes start with another erosion, and the first one's job makes its mask while the
    second starts: after it read the last call's settings, or between its look at the mask and the
    rename (late)"""
    from petakit5d.io import write_zarr
    from petakit5d.jobs import publish

    d = DS(tmp_path, n_t=2)
    mask = stopped_run(d, edge_erosion=2)
    monkeypatch.setattr(D._Loop, "run", lambda self, s: None)
    real, same, made = D._read_parameters, publish._is_same, []

    def other_process():
        if not made:
            made.append(1)
            os.rename(mask, tmp_path / "old_mask")
            write_zarr(np.full(IM, 7, np.uint8), str(mask))

    def read(path):
        pr = real(path)
        if not late:
            other_process()
        return pr

    def is_same(path, st):
        ok = same(path, st)
        if late:
            other_process()
        return ok

    monkeypatch.setattr(D, "_read_parameters", read)
    monkeypatch.setattr(publish, "_is_same", is_same)
    run_wrapper(d, edge_erosion=4)
    assert made and os.listdir(mask.parent) == [mask.name] and np.all(_read(str(mask)) == 7)


def test_widefield_demo_settings_with_plain_filenames(tmp_path):
    from petakit5d import matlab
    from petakit5d.testing.synth import centroid

    data = tmp_path / "Widefield"
    data.mkdir()
    pos = (16, 24, 22)
    im = beads(IM, np.array([pos], float), BLUR, 1000.0, float(BG))
    write_tiff(str(data / "WF_raw.tif"), np.floor(im + np.float32(0.5)).astype(np.uint16))
    write_tiff(str(data / "WF_PSF.tif"), psf_raw())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        matlab.XR_decon_data_wrapper(
            [str(data) + "/"], "resultDirName", "matlab_decon_omw", "xyPixelSize", 0.157, "dz",
            0.1, "Reverse", True, "ChannelPatterns", ["WF_raw"], "PSFFullpaths",
            [str(data / "WF_PSF.tif")], "dzPSF", 0.1, "parseSettingFile", False, "RLmethod",
            "omw", "wienerAlpha", 0.02, "OTFCumThresh", 0.65, "skewed", True, "hannWinBounds",
            [0.8, 1.2], "Background", 100, "DeconIter", 3, "fixIter", True, "EdgeErosion", 0,
            "Save16bit", True, "zarrFile", False, "saveZarr", False, "parseCluster", False,
            "largeFile", False, "GPUJob", False, "debug", False, "cpusPerTask", 4, "ConfigFile",
            "", "GPUConfigFile", "", "mccMode", False,
        )  # fmt: skip
    out = _read(data / "matlab_decon_omw" / "WF_raw.tif")
    assert out.shape == IM
    assert out.max() > 1.5 * 1000, "The bead was not sharpened."
    np.testing.assert_allclose(centroid(out.astype(np.float32), pos, 6), pos, atol=0.1)


def test_deconvolved_data_can_be_deskewed_and_rotated(tmp_path):
    """demo_RL_deconvolution step 5 (the dataset wrapper is D04's; here its file function)"""
    from petakit5d.deskew_rotate import deskew_rotate_file

    d = DS(tmp_path)
    run_wrapper(d, decon_iter=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for f in (d.raws[0], d.out(d.fsns[0])):
            deskew_rotate_file(f, XY, DZ, reverse=True)
    raw = _read(d.data + f"DSR/{d.fsns[0]}.tif")
    decon = _read(d.data + f"matlab_decon/DSR/{d.fsns[0]}.tif")
    assert decon.shape == raw.shape and decon.max() > raw.max()


def test_parameters_are_saved_as_given(tmp_path):
    from petakit5d.io import read_mat

    d = DS(tmp_path)
    run_wrapper(d, decon_iter=2, batch_size=(16, 64, 32), skewed=None)
    dp = d.data + "matlab_decon/"
    pr = json.loads(Path(dp + "parameters.json").read_text())
    assert pr["deconIter"] == 2 and pr["batchSize"] == [64, 32, 16]
    assert pr["dataPaths"] == [slash_path(d.data)] and pr["skewed"] == [] and pr["uuid"] == ""
    assert pr["channelPatterns"] == d.channels and pr["psfFullpaths"] == [
        slash_path(p) for p in d.psfs
    ]
    mat = read_mat(dp + "parameters.mat")["pr"]
    assert list(np.ravel(mat["batchSize"])) == [64, 32, 16]


def test_missing_psf_raises(tmp_path):
    d = DS(tmp_path)
    with pytest.raises(D.DeconDatasetError, match="PSF file .*none.tif does not exist!"):
        run_wrapper(d, psf_fullpaths=[str(tmp_path / "none.tif")])


def test_a_file_of_two_channels_raises(tmp_path):
    """MATLAB's function string would hold both channels' values"""
    d = DS(tmp_path)
    with pytest.raises(D.DeconDatasetError, match="2 channel patterns"):
        run_wrapper(d, channel_patterns=["CamA_ch0", "CamA"], psf_fullpaths=d.psfs * 2)


def test_a_young_tmp_marker_is_another_process_file(tmp_path, monkeypatch):
    """(local mode) a file whose .tmp marker is younger than unit_wait_time is left to the
    process that made it; an older one is taken over"""
    d = DS(tmp_path, n_t=2)
    os.makedirs(d.data + "matlab_decon")
    marker = d.data + f"matlab_decon/{d.fsns[0]}.tmp"
    Path(marker).touch()
    waits = []

    def wait(groups, t):
        waits.append(t)
        os.utime(marker, (1, 1))
        return False

    monkeypatch.setattr(jfiles, "wait_for_files", wait)
    run_wrapper(d, decon_iter=2)
    assert waits == [30.0]
    assert os.path.isfile(d.out(d.fsns[0])) and not os.path.exists(marker)


def test_a_marker_just_renewed_is_left_though_stat_shows_it_old(tmp_path, monkeypatch, stat_shows):
    """another machine took the file a moment ago and this one's stat still gives the marker's
    earlier time: the file is left to it"""
    d = DS(tmp_path)
    os.makedirs(d.data + "matlab_decon")
    marker = d.data + f"matlab_decon/{d.fsns[0]}.tmp"
    Path(marker).touch()
    stat_shows(marker, 1000)
    waits = []

    def wait(groups, t):
        waits.append(os.path.exists(d.out(d.fsns[0])))
        os.utime(marker, (1, 1))
        return False

    monkeypatch.setattr(jfiles, "wait_for_files", wait)
    run_wrapper(d, decon_iter=1)
    assert waits == [False] and os.path.isfile(d.out(d.fsns[0]))


def test_zarr_results_have_matlabs_marker_name(tmp_path, monkeypatch):
    d = DS(tmp_path)
    seen = []
    real = D._mark

    def mark(c, limit):
        assert real(c, limit) and os.path.exists(c["tmp_marker"])
        seen.append(c["tmp_marker"])
        return True

    monkeypatch.setattr(D, "_mark", mark)
    run_wrapper(d, decon_iter=1, save_zarr=True)
    assert seen and seen[0].endswith(f"/{d.fsns[0]}..tmp")
    assert not os.path.exists(seen[0])


@pytest.mark.gpu
def test_wrapper_gpu_job_matches_cpu(tmp_path):
    """(DeconGPUTest/wrapperGPUJobMatchesCPU) uint16 results within rounding (1 count)"""
    d = DS(tmp_path, noisy=True)
    for gpu in (False, True):
        run_wrapper(
            d, rl_method="omw", decon_iter=2, skewed=False, gpu_job=gpu,
            result_dir_name=f"decon_gpu_{int(gpu)}",
        )  # fmt: skip
    a = _read(d.out(d.fsns[0], "decon_gpu_1")).astype(np.float64)
    b = _read(d.out(d.fsns[0], "decon_gpu_0")).astype(np.float64)
    assert np.all(np.abs(a - b) <= np.maximum(1, 1e-3 * np.abs(b)))


def test_original_method_runs(tmp_path):
    # MATLAB's deconvlucy (decon.other_methods; its oracle cases are in test_other_methods.py)
    d = DS(tmp_path)
    run_wrapper(d, rl_method="original", decon_iter=2)
    for f in d.fsns:
        assert os.path.exists(d.out(f)), f


def test_original_method_works_with_multiple_batches(tmp_path):
    """(MATLAB: originalMethodWorksWithMultipleBatches) 'original' used to skip the deconBbox
    crop, so the batches of the in-memory large-file path couldn't be placed"""
    d = DS(tmp_path)
    run_wrapper(
        d, rl_method="original", decon_iter=3, edge_erosion=0, large_file=True,
        batch_size=(16, 24, 24),
    )  # fmt: skip
    out = _read(d.out(d.fsns[0]))
    assert out.dtype == np.uint16 and out.shape == IM and out.max() > 0


def test_original_method_batches_are_copied_by_the_mex(tmp_path, monkeypatch):
    """(MATLAB: originalMethodBatchesAreCopiedByTheMex) RLMethod 'original' returns single
    batches, which the in-memory large-file path converts to the result's class before
    ``indexing_3d`` (indexing3d_mex) places them: the same image as a plain assignment, one copy
    per batch, each of the output class"""
    from petakit5d.decon import large as L
    from petakit5d.kernels import crop as KC

    d = DS(tmp_path)
    out_fn = str(tmp_path / "large" / f"{d.fsns[0]}.tif")
    # batches of (16, 24, 24) of the (32, 48, 44) image: 8
    args = (d.raws[0], d.psfs[0], out_fn, XY, DZ)
    kw = {"background": BG, "dz_psf": DZ, "decon_iter": 3, "edge_erosion": 0,
          "rl_method": "original", "batch_size": (16, 24, 24), "use_gpu": False,
          "parse_cluster": False}  # fmt: skip
    L.decon_large_in_memory(*args, **kw)
    out = _read(out_fn)
    os.remove(out_fn)
    assert out.dtype == np.uint16 and out.shape == IM and out.max() > 0

    # the same image as the assignment (the copy replaced by NumPy's)
    def assign(dst, box, region, **_):
        z0, y0, x0, z1, y1, x1 = box
        dst[z0:z1, y0:y1, x0:x1] = region
        return dst

    with monkeypatch.context() as mp:
        mp.setattr(KC, "indexing_3d", assign)
        L.decon_large_in_memory(*args, **kw)
    np.testing.assert_array_equal(_read(out_fn), out)
    os.remove(out_fn)

    # one copy per batch, of the output class, of single batches (spies)
    calls, batches = [], []
    real, real_batch = KC.indexing_3d, L._rl_batch

    def spy(dst, box, region, **k):
        calls.append(region.dtype)
        return real(dst, box, region, **k)

    def batch_spy(*a, **k):
        r = real_batch(*a, **k)
        batches.append(np.asarray(r).dtype)
        return r

    monkeypatch.setattr(KC, "indexing_3d", spy)
    monkeypatch.setattr(L, "_rl_batch", batch_spy)
    L.decon_large_in_memory(*args, **kw)
    assert batches == [np.dtype(np.float32)] * 8
    assert calls == [np.dtype(np.uint16)] * 8
    np.testing.assert_array_equal(_read(out_fn), out)


# ---------------------------------------------------------------------------------------------
# a dataset resumed with other settings
# ---------------------------------------------------------------------------------------------

RL15 = {"rl_method": "simplified", "decon_iter": 15}


def call_on_results(*ds: DS, made=True, **kw) -> list[str]:
    """a call whose results all exist (nothing is deconvolved; ``made`` False: as they are); its
    warnings of other settings"""
    for d in ds:
        for f in d.fsns if made else []:
            os.makedirs(os.path.dirname(d.out(f)), exist_ok=True)
            Path(d.out(f)).touch()
    args = {
        "channel_patterns": ds[0].channels, "psf_fullpaths": ds[0].psfs, "xy_pixel_size": XY,
        "dz": DZ, "dz_psf": DZ, "parse_cluster": False, "gpu_job": False,
    }  # fmt: skip
    args.update(kw)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        D.decon_dataset([d.data for d in ds], **args)
    other = "petakit5d:decon:resumedWithOtherSettings"
    return [str(x.message) for x in w if getattr(x.message, "identifier", "") == other]


def test_a_dataset_resumed_with_another_method_warns_once(tmp_path):
    # a dataset an earlier version started with its default (RL, 15 iterations), resumed without
    # naming the method: OMW with 2
    d = DS(tmp_path, n_t=3)
    assert call_on_results(d, **RL15) == []
    assert call_on_results(d, **RL15) == []
    (text,) = call_on_results(d)
    assert "RLMethod 'simplified' (now 'omw')" in text and "deconIter 15 (now 2)" in text
    assert text.count("(now ") == 2, text
    assert "matlab_decon" in text and "3 of 3" in text
    # (parameters.json holds the last call's settings, as before)
    params = json.loads(Path(d.data + "matlab_decon/parameters.json").read_text())
    assert (params["RLMethod"], params["deconIter"]) == ("omw", 2)
    assert call_on_results(d) == []


@pytest.mark.parametrize(
    ("first", "then", "names"),
    [
        ({"background": 100}, {"background": 90}, ["background 100 (now 90)"]),
        ({"dz_psf": 0.1}, {}, ["dzPSF 0.1 (now 0.2)"]),
        ({"edge_erosion": 4}, {"edge_erosion": 8}, ["edgeErosion 4 (now 8)"]),
        ({"save_16bit": True}, {"save_16bit": False}, ["save16bit true (now false)"]),
        ({"wiener_alpha": 0.01}, {}, ["wienerAlpha 0.01 (now 0.005)"]),
        # the same settings in another form, and settings that don't change the results
        ({"background": None}, {"background": 100}, []),
        ({"rl_method": "OMW"}, {"rl_method": "omw"}, []),
        ({**RL15, "wiener_alpha": 0.01}, RL15, []),
        ({"batch_size": (64, 64, 64)}, {}, []),
        ({"xy_pixel_size": XY}, {"xy_pixel_size": (XY, XY)}, []),
        ({"mask_fullpaths": ()}, {"mask_fullpaths": [""]}, []),
        ({"xy_pixel_size": (XY, 0.1)}, {}, ["xyPixelSize [0.108, 0.1] (now 0.108)"]),
        ({"cpus_per_task": 4, "uuid": "abcd", "max_trial_num": 1}, {"master_compute": False}, []),
        # the port's own options (recorded where they aren't MATLAB's way)
        ({"edge_fill": "mean"}, {}, ["edgeFill 'mean' (now 'none')"]),
        ({"edge_fill": "mean"}, {"edge_fill": "MEAN"}, []),
        ({"edge_fill": "mean"}, {"edge_fill": "Lines"}, ["edgeFill 'mean' (now 'lines')"]),
        ({}, {"edge_fill": "none", "fft_padding": "mirror", "gpu_spectra": "full"}, []),
        ({}, {"edge_fill": "mean"}, ["edgeFill 'none' or not recorded (now 'mean')"]),
        ({"fft_padding": "none"}, {}, ["fftPadding 'none' or not recorded (now 'mirror')"]),
        ({}, {"fft_padding": "none"}, ["fftPadding 'mirror' (now 'none')"]),
        ({"fft_padding": "none"}, {"fft_padding": "none"}, []),
        ({"fft_padding": "none", **RL15}, RL15, []),
        ({"gpu_spectra": "half"}, {}, []),  # (on the CPU)
    ],
)
def test_a_resumed_dataset_names_the_settings_that_differ(tmp_path, first, then, names):
    d = DS(tmp_path)
    call_on_results(d, **first)
    got = call_on_results(d, **then)
    assert len(got) == (1 if names else 0), got
    if names:
        assert all(n in got[0] for n in names) and got[0].count("(now ") == len(names)


def test_a_resumed_dataset_names_the_older_mask_that_is_used(tmp_path):
    """the first file's result is there and keeps its mask: the missing files get that erosion"""
    d = DS(tmp_path, n_t=2, zero_cols=True)
    call_on_results(d, made=False, edge_erosion=2)
    assert "older mask" not in call_on_results(d, made=False, edge_erosion=3)[0]
    os.remove(d.out(d.fsns[1]))
    (text,) = call_on_results(d, made=False, edge_erosion=6)
    assert f"the missing ones are eroded with the older mask {slash_path(d.data)}" in text
    from petakit5d.decon.erosion import decon_mask_edge_erosion

    out = _read(d.out(d.fsns[1]))
    old, new = (decon_mask_edge_erosion(_read(d.raws[0]) > 0, e) for e in (2, 6))
    assert not out[~old].any() and out[~new].any()
    # (the way out that it names)
    shutil.rmtree(d.data + f"matlab_decon/Masks/{d.fsns[0]}_eroded.zarr")
    os.remove(d.out(d.fsns[1]))
    before = files_of(d.out(d.fsns[0]))
    call_on_results(d, made=False, edge_erosion=6)
    out = _read(d.out(d.fsns[1]))
    assert files_of(d.out(d.fsns[0])) == before and not out[~new].any() and out[new].any()


def _stopped(monkeypatch, d, **kw):
    """a call that is stopped after it recorded its settings"""
    with monkeypatch.context() as m:
        m.setattr(D._Loop, "run", lambda self, s: None)
        return call_on_results(d, made=False, **kw)


def _older_mask_said(d, **kw):
    """a call as ``run_wrapper``'s; the texts of its warnings of an older mask"""
    said, warn = [], D._warn

    def keep(message, identifier=""):
        said.extend([message] if identifier == "petakit5d:decon:olderMask" else [])
        warn(message, identifier)

    with pytest.MonkeyPatch.context() as m:
        m.setattr(D, "_warn", keep)
        run_wrapper(d, decon_iter=2, **kw)
    return said


def test_an_older_mask_is_named_after_the_call_was_stopped_and_started_again(tmp_path, monkeypatch):
    """(parity row DC8) the stopped call's record passed for the mask's, so that the second start
    eroded the missing files with the older mask without a word"""
    d = DS(tmp_path, n_t=3, zero_cols=True)
    fn = Path(d.data + "matlab_decon/parameters.json")
    run_wrapper(d, decon_iter=2, edge_erosion=2)
    assert "olderMasks" not in json.loads(fn.read_text())
    for f in d.fsns[1:]:
        os.remove(d.out(f))
    assert "older mask" in _stopped(monkeypatch, d, decon_iter=2, edge_erosion=6)[0]
    _stopped(monkeypatch, d, decon_iter=2, edge_erosion=6)
    (text,) = _older_mask_said(d, edge_erosion=6)
    assert "2 missing results" in text and "edgeErosion 2" in text and "_eroded.zarr" in text
    # nothing is missing any more, or the mask is this call's: nothing to say
    assert _older_mask_said(d, edge_erosion=6) == []
    os.remove(d.out(d.fsns[1]))
    shutil.rmtree(d.data + f"matlab_decon/Masks/{d.fsns[0]}_eroded.zarr")
    assert _older_mask_said(d, edge_erosion=6) == []
    os.remove(d.out(d.fsns[1]))
    assert _older_mask_said(d, edge_erosion=6) == []
    assert "olderMasks" not in json.loads(fn.read_text())


def test_an_older_mask_is_not_named_for_a_call_with_its_settings(tmp_path, monkeypatch):
    d = DS(tmp_path, n_t=2)
    run_wrapper(d, decon_iter=2, edge_erosion=2)
    os.remove(d.out(d.fsns[1]))
    _stopped(monkeypatch, d, decon_iter=2, edge_erosion=6)
    # (back to the mask's own erosion: DC6 names the settings, not an older mask)
    (text,) = _stopped(monkeypatch, d, decon_iter=2, edge_erosion=2)
    assert "edgeErosion 6 (now 2)" in text and "older mask" not in text
    assert _older_mask_said(d, edge_erosion=2) == []


def test_an_older_mask_is_made_again_once_its_result_is_removed(tmp_path, monkeypatch, capsys):
    """(parity row DC8) it passed for a mask of the stopped call"""
    from petakit5d.decon.erosion import decon_mask_edge_erosion

    d = DS(tmp_path, n_t=2, zero_cols=True)
    run_wrapper(d, decon_iter=2, edge_erosion=2)
    os.remove(d.out(d.fsns[1]))
    _stopped(monkeypatch, d, decon_iter=2, edge_erosion=6)
    os.remove(d.out(d.fsns[0]))
    capsys.readouterr()
    assert _older_mask_said(d, edge_erosion=6) == []
    assert "_eroded.zarr is removed and made again" in capsys.readouterr().out
    mask = _read(d.data + f"matlab_decon/Masks/{d.fsns[0]}_eroded.zarr") > 0
    np.testing.assert_array_equal(mask, decon_mask_edge_erosion(_read(d.raws[0]) > 0, 6))


def test_an_older_mask_is_named_after_a_call_for_another_channel(tmp_path, monkeypatch):
    """(each channel with a call of its own, into one folder)"""
    d = DS(tmp_path, cams=("A", "B"), n_t=2)

    def one(c):
        return {"channel_patterns": [d.channels[c]], "psf_fullpaths": [d.psfs[c]]}

    run_wrapper(d, decon_iter=2, edge_erosion=2, **one(0))
    os.remove(d.out(d.fsns[1]))
    _stopped(monkeypatch, d, decon_iter=2, edge_erosion=6, **one(0))
    _stopped(monkeypatch, d, decon_iter=2, edge_erosion=6, **one(1))
    (text,) = _older_mask_said(d, edge_erosion=6, **one(0))
    assert "1 missing results" in text and "edgeErosion 2" in text


@pytest.mark.parametrize(
    "said", [[1], "x", {"mask": 3}, {"mask": {"time": "5"}}, {"mask": {}}, None]
)
def test_a_record_of_older_masks_in_another_form_is_left_out(said):
    """(a file changed by hand, or of a later version)"""
    st = os.stat(__file__)
    assert D._mask_records({"olderMasks": said}, {"mask": st}) == {}
    right = {"mask": {"time": str(st.st_mtime_ns)}}
    assert D._mask_records({"olderMasks": right}, {"mask": st}) == right


def test_a_call_that_ends_without_its_psf_has_named_the_other_settings(tmp_path):
    """the call has recorded its settings by then, so the next one finds nothing to name"""
    d = DS(tmp_path)
    call_on_results(d, **RL15)
    with pytest.warns(UserWarning, match="deconIter 15"), pytest.raises(D.DeconDatasetError):
        D.decon_dataset(
            [d.data], channel_patterns=d.channels, psf_fullpaths=[str(tmp_path / "none.tif")],
            xy_pixel_size=XY, dz=DZ, dz_psf=DZ, parse_cluster=False, gpu_job=False,
        )  # fmt: skip


def test_spectra_are_compared_between_gpu_calls():
    pr = {"channelPatterns": ["a"], "RLMethod": "omw", "GPUJob": True}
    for given, want in ((None, "full"), ("half", "half")):
        own = {} if given is None else {"gpuSpectra": given}
        assert D._file_settings({**pr, **own}, "/d/", "a")["gpuSpectra", ""] == want
    assert ("gpuSpectra", "") not in D._file_settings({**pr, "GPUJob": False}, "/d/", "a")


def test_a_gpu_dataset_started_on_full_spectra_and_resumed(tmp_path, monkeypatch):
    """the default of OMW on a GPU changed to half spectra (DC4): the kept files are named, once;
    with the old value, on the CPU, and beside another method there is nothing to say"""
    from petakit5d.decon import spectra

    d = DS(tmp_path)
    old = "gpuSpectra 'full' or not recorded (now 'half')"
    with monkeypatch.context() as m:
        m.setattr(spectra, "HALF_BY_DEFAULT", ())  # (the versions before)
        call_on_results(d, gpu_job=True)
    # (a CPU call and its record know nothing of the spectra)
    assert call_on_results(d) == []
    fn = Path(d.data + "matlab_decon/parameters.json")
    assert "gpuSpectra" not in json.loads(fn.read_text())
    call_on_results(d, gpu_job=True, gpu_spectra="full")
    assert call_on_results(d, gpu_job=True, gpu_spectra="full") == []
    (text,) = call_on_results(d, gpu_job=True)
    assert old in text and text.count("(now ") == 1
    assert json.loads(fn.read_text())["gpuSpectra"] == "half"
    assert call_on_results(d, gpu_job=True) == []
    # (and back to full spectra)
    (text,) = call_on_results(d, gpu_job=True, gpu_spectra="full")
    assert "gpuSpectra 'half' (now 'full')" in text and text.count("(now ") == 1
    (text,) = call_on_results(d, gpu_job=True)
    assert old in text
    (text,) = call_on_results(d, gpu_job=True, **RL15)
    assert "gpuSpectra" not in text and "RLMethod 'omw' (now 'simplified')" in text


def test_the_ports_options_follow_matlabs_fields(tmp_path):
    """parameters.json: MATLAB's fields first and unchanged, byte for byte its file for a call that
    runs MATLAB's way; parameters.mat is MATLAB's"""
    d = DS(tmp_path)
    fn = Path(d.data + "matlab_decon/parameters.json")
    call_on_results(d, fft_padding="none", gpu_spectra="full", edge_fill="none", gpu_job=True)
    plain = fn.read_text()
    assert not set(json.loads(plain)) & set(D._OWN_SETTINGS)
    call_on_results(d)
    cpu = {**json.loads(plain), "GPUJob": False, "fftPadding": "mirror"}
    assert json.loads(fn.read_text()) == cpu
    call_on_results(d, edge_fill="Mean", gpu_job=True)
    pr = json.loads(fn.read_text())
    assert list(pr)[-3:] == list(D._OWN_SETTINGS)
    assert [pr.pop(k) for k in D._OWN_SETTINGS] == ["mirror", "half", "mean"]
    assert pr == json.loads(plain)
    from petakit5d.io import read_mat

    mat = read_mat(d.data + "matlab_decon/parameters.mat")["pr"]
    assert not set(mat) & set(D._OWN_SETTINGS)


def test_channels_are_compared_with_their_own_settings(tmp_path):
    d = DS(tmp_path, cams=("A", "B"))
    call_on_results(d, background=[100, 110])
    b = {"channel_patterns": ["CamB_ch0"], "psf_fullpaths": d.psfs[1:]}
    assert call_on_results(d, **b, background=110) == []
    call_on_results(d, background=[100, 110])
    (text,) = call_on_results(d, **b, background=100)
    assert "background 110 (now 100)" in text and "CamB_ch0" in text and "1 of 1" in text


def test_the_same_files_by_another_path_are_the_same(tmp_path, monkeypatch):
    a, b = DS(tmp_path / "a"), DS(tmp_path / "b")
    call_on_results(a, b, decon_iter=[2, 5])
    # (relative paths, and with a detour)
    monkeypatch.chdir(tmp_path)
    a.data, b.data = "a/data/", "b/../b/data/"
    psfs = ["a/psf/../psf/" + os.path.basename(a.psfs[0])]
    assert call_on_results(a, b, decon_iter=[2, 5], psf_fullpaths=psfs) == []
    (text,) = call_on_results(b, decon_iter=2, psf_fullpaths=psfs)
    assert "deconIter 5 (now 2)" in text
    (text,) = call_on_results(b, decon_iter=2, psf_fullpaths=b.psfs)
    assert "psfFullpaths" in text and text.count("(now ") == 1


def test_iterations_are_compared_per_dataset(tmp_path):
    a, b = DS(tmp_path / "a"), DS(tmp_path / "b")
    call_on_results(a, b, decon_iter=[2, 5])
    assert call_on_results(b, decon_iter=5, psf_fullpaths=a.psfs) == []
    call_on_results(a, b, decon_iter=[2, 5])
    (text,) = call_on_results(a, b, decon_iter=[2, 7])
    assert "deconIter 5 (now 7)" in text
    assert slash_path(b.data) in text and slash_path(a.data) not in text


def test_no_warning_where_nothing_is_kept(tmp_path):
    a, b = DS(tmp_path / "a"), DS(tmp_path / "b")
    call_on_results(a, b, **RL15)
    params = Path(a.data + "matlab_decon/parameters.json")
    # (one warning for the call, with both folders)
    (text,) = call_on_results(a, b)
    assert slash_path(a.data) in text and slash_path(b.data) in text
    # no result of this call's files, a folder overwritten, a file that is no JSON or not there
    call_on_results(a, **RL15)
    os.remove(a.out(a.fsns[0]))
    assert call_on_results(a, made=False, decon_iter=1) == []
    assert "omw" in params.read_text() and os.path.getsize(a.out(a.fsns[0])) > 0
    call_on_results(a, **RL15)
    assert call_on_results(a, made=False, decon_iter=1, overwrite=True) == []
    params.write_text("{")
    assert call_on_results(a, **RL15) == []
    params.unlink()
    assert call_on_results(a) == []


# ---------------------------------------------------------------------------------------------
# DeconWrapperTest in intent: cluster mode against the fake Slurm
# ---------------------------------------------------------------------------------------------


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


def gpu_config(folder: Path, **over) -> str:
    """a GPU job config like the production one for 16-core nodes with 4 GPUs (made-up names)"""
    cfg = {
        "SlurmParam": "-p gpu_test -n1 --mem-per-cpu=32128M --gres=gpu:1",
        "MemPerCPU": 31.375,
        "maxCPUNum": 16,
        "minCPUNum": 4,
    }
    cfg.update(over)
    n = len(list(folder.glob("gpu_config_*.json")))
    fn = folder / f"gpu_config_{n}.json"
    fn.write_text(json.dumps(cfg))
    return str(fn)


def cluster(d: DS, logs: Path | None = None, **kw):
    logs = logs or d.root / "logs"
    logs.mkdir(exist_ok=True)
    kw.setdefault("parse_cluster", True)
    kw.setdefault("job_log_dir", str(logs))
    run_wrapper(d, **kw)


@pytest.fixture
def submitted(monkeypatch):
    """the task record of each sbatch submission, in order (the call's task folders go with it)"""
    out: list[dict] = []
    real = single.submit_single_job

    def spy(task, *a, **kw):
        r = real(task, *a, **kw)
        if r[2] > 0:
            out.append(task.record())
        return r

    monkeypatch.setattr(single, "submit_single_job", spy)
    return out


def job_files(records) -> list[list[str]]:
    res = []
    for t in records:
        f = t["kwargs"]["frame_fullpaths"]
        f = [f] if isinstance(f, str) else f
        res.append([os.path.splitext(os.path.basename(x))[0] for x in f])
    return res


def cpus_of(fake) -> list[int]:
    return [int(re.search(r"--cpus-per-task=(\d+)", c).group(1)) for c in fake.calls("sbatch")]


@POSIX
def test_cluster_mode_checks_few_jobs_soon(tmp_path, fake_slurm, monkeypatch):
    d = DS(tmp_path)
    waits = []
    monkeypatch.setattr(jfiles, "wait_for_files", lambda g, t: waits.append(t) or False)
    cluster(d, max_trial_num=2)
    assert fake_slurm.call_count("sbatch") == 2
    assert waits == [3.0, 3.0]


@POSIX
def test_the_command_line_ends_with_1_without_all_results(tmp_path, fake_slurm, monkeypatch):
    """(parity row TL1) the fake jobs make no results; the function itself doesn't raise. With all
    results there: 0"""
    from petakit5d.cli.main import main

    d = DS(tmp_path)
    monkeypatch.setattr(jfiles, "wait_for_files", lambda g, t: False)
    (tmp_path / "logs").mkdir()
    kw = {"channel_patterns": d.channels, "psf_fullpaths": d.psfs, "dz": DZ, "dz_psf": DZ,
          "background": BG, "gpu_job": False, "parse_cluster": True, "max_trial_num": 1,
          "decon_iter": 2, "job_log_dir": str(tmp_path / "logs")}  # fmt: skip
    argv = [f"--{k.replace('_', '-')}={json.dumps(v)}" for k, v in kw.items()]
    call = ["decon_dataset", json.dumps([d.data]), *argv]
    with pytest.warns(single.SingleJobWarning, match="The deconvolution ends: 1 result not made"):
        assert main(call) == 1
    call[call.index("--parse-cluster=true")] = "--parse-cluster=false"
    assert main(call) == 0 and os.path.isfile(d.out(d.fsns[0]))


def test_zarr_files_are_found_without_zarr_file(tmp_path, capsys):
    """(pipeline's parity row PL5) MATLAB's decon of a zarr folder without zarrFile, of a folder
    without a match and of an empty one ends as if done"""
    from petakit5d.pipeline import MatlabError

    d = DS(tmp_path / "z", zarr=True)
    run_wrapper(d)
    assert os.path.isfile(d.out(d.fsns[0])), "the results keep save_zarr's format"
    assert capsys.readouterr().out.count("The input files are zarr") == 1
    pr = json.loads(Path(f"{d.data}matlab_decon/parameters.json").read_text())
    assert pr["zarrFile"] is True
    with pytest.raises(MatlabError, match="zarr_file=False was given"):
        run_wrapper(d, zarr_file=False, result_dir_name="other")
    with pytest.raises(MatlabError, match="There is no .tif or .zarr file to work on"):
        run_wrapper(d, channel_patterns=["CamZ"], result_dir_name="other")
    assert not os.path.exists(f"{d.data}other")
    # (finished, and the raw files moved away since: MATLAB's warnings, as before)
    for fsn in d.fsns:
        shutil.rmtree(f"{d.data}{fsn}.zarr")
    # (run_wrapper hides the warnings)
    with pytest.warns(UserWarning, match="No Tiff format"):
        D.decon_dataset([d.data], channel_patterns=d.channels, psf_fullpaths=d.psfs, dz=DZ,
                        dz_psf=DZ, parse_cluster=False)  # fmt: skip
    with pytest.raises(MatlabError, match="There is no .tif or .zarr file to work on"):
        run_wrapper(d, overwrite=True)
    assert os.path.isfile(d.out(d.fsns[0]))


@POSIX
def test_cluster_mode_ends_soon_after_the_last_result(
    tmp_path, fake_slurm, pauses, monkeypatch, submitted
):
    d = DS(tmp_path)
    out = d.out(d.fsns[0])
    n = [0]
    real = jfiles.batch_file_exist

    def look(paths, *a, **kw):
        n[0] += 1
        if n[0] == 2:
            Path(out).touch()
        return real(paths, *a, **kw)

    monkeypatch.setattr(jfiles, "batch_file_exist", look)
    cluster(d, max_trial_num=2)
    assert fake_slurm.call_count("sbatch") == 1, "The job was submitted again."
    assert pauses == [1.0, 1.0], "The wrapper did not go on within a second of the result."


@POSIX
def test_cluster_mode_submits_files_soon_after_their_mask(
    tmp_path, fake_slurm, pauses, monkeypatch
):
    from petakit5d.io import write_zarr

    d = DS(tmp_path, n_t=2)
    mask = d.data + f"matlab_decon/Masks/{d.fsns[0]}_eroded.zarr"
    os.makedirs(os.path.dirname(mask))
    fake_slurm.set_job_states("1000_1", ["R", "done"], [d.out(d.fsns[0])])
    calls = [0]

    def pause(t):
        calls[0] += 1
        pauses.append(t)
        if calls[0] == 2:
            write_zarr(np.ones(IM, np.uint8), mask)

    monkeypatch.setattr(jfiles, "_pause", pause)
    cluster(d, edge_erosion=2, max_trial_num=1)
    assert fake_slurm.call_count("sbatch") == 2
    # two seconds until the mask, then a whole wait for the second file's job
    assert pauses[:2] == [1.0, 1.0] and sum(pauses[2:]) == pytest.approx(3.0)


@POSIX
def test_cluster_mode_sees_masks_other_nodes_just_made(
    tmp_path, fake_slurm, pauses, monkeypatch, submitted
):
    """the mask check is the wait's (batch_file_exist): here only it sees the mask"""
    from petakit5d import io

    d = DS(tmp_path, n_t=2)
    real = jfiles.batch_file_exist
    monkeypatch.setattr(
        jfiles,
        "batch_file_exist",
        lambda paths, *a, **kw: [
            str(p).endswith("_eroded.zarr") or r
            for p, r in zip(paths, real(paths, *a, **kw), strict=True)
        ],
    )
    sz = io.get_image_size
    monkeypatch.setattr(io, "get_image_size", lambda p: IM if p.endswith("_eroded.zarr") else sz(p))
    cluster(d, edge_erosion=2, max_trial_num=1)
    assert fake_slurm.call_count("sbatch") == 2
    assert sum(pauses) == pytest.approx(3.0), (
        "The second file was not submitted in the first round."
    )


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
@pytest.mark.parametrize("batch", [1, 2])
def test_a_refused_file_does_not_end_the_call(
    tmp_path, fake_slurm, pauses, monkeypatch, capsys, batch
):
    d = DS(tmp_path, n_t=3)
    asked = refuse_task(monkeypatch, 3)
    cluster(d, max_trial_num=2, task_batch_num=batch)
    assert asked == [3], "the refused file was submitted again"
    # (the two others: a job each, or one job and then a job each)
    assert fake_slurm.call_count("sbatch") == (4 if batch == 1 else 3)
    said = capsys.readouterr()
    assert said.err.count("is given up") == 1 and d.fsns[2] in said.err
    # (the fake jobs of the others make no results)
    assert f"The deconvolution ends: 3 results not made: {', '.join(d.fsns)}" in said.out


@POSIX
def test_files_waiting_for_the_mask_of_a_refused_file_are_given_up(
    tmp_path, fake_slurm, pauses, monkeypatch, capsys
):
    d = DS(tmp_path, n_t=2)
    refuse_task(monkeypatch, 1)
    waits = watch_rounds(monkeypatch)
    cluster(d, edge_erosion=2, max_trial_num=2)
    # (the mask is waited for as long as shared storage may show it late)
    assert jfiles.LATE_FILE_TIME <= sum(waits) <= jfiles.LATE_FILE_TIME + 6
    assert fake_slurm.call_count("sbatch") == 0
    err = capsys.readouterr().err
    assert err.count("is given up") == 2
    lost_mask(err, d, "Slurm refuses its job")


def watch_rounds(monkeypatch, hook=None) -> list[float]:
    """the rounds' waits, on a clock they move: fails if the call doesn't end (hook: called in
    each)"""
    waits: list[float] = []

    def wait(groups, t):
        waits.append(t)
        if hook is not None:
            hook(len(waits))
        assert len(waits) < 100, "the call still runs"
        return False

    monkeypatch.setattr(jfiles, "wait_for_files", wait)
    monkeypatch.setattr(jfiles, "_clock", lambda: sum(waits))
    return waits


def no_mask(n: int) -> str:
    return (
        f"its result is there, but it made no mask in {n} {'try' if n == 1 else 'tries'} (a file "
        "deconvolved in blocks makes none: set erode_by_ftp to False)"
    )


def lost_mask(err: str, d: DS, why: str, files=slice(1, None)) -> None:
    """one warning names the files that wait for the first time point's mask, and why none comes"""
    lines = [x for x in err.splitlines() if "is given up" in x and "_eroded.zarr" in x]
    assert len(lines) == 1, err
    assert ", ".join(d.fsns[files]) + ". With" in lines[0] and lines[0].endswith(f"none: {why}.")
    assert f"{d.fsns[0]}_eroded.zarr" in lines[0] and os.path.basename(d.raws[0]) in lines[0]


@POSIX
@pytest.mark.parametrize("batch", [1, 2])
def test_files_waiting_for_a_mask_end_once_the_first_file_s_tries_are_used_up(
    tmp_path, fake_slurm, pauses, monkeypatch, capsys, batch
):
    """(parity row DC7) the jobs of the first time point end without a result: the files that
    wait for its mask are given up (MATLAB, and the port before, waited for ever)"""
    d = DS(tmp_path, n_t=3)
    watch_rounds(monkeypatch)
    cluster(d, edge_erosion=2, max_trial_num=2, task_batch_num=batch)
    assert fake_slurm.call_count("sbatch") == 2, "only the first file's tries"
    said = capsys.readouterr()
    lost_mask(said.err, d, "it made no result in 2 tries")
    assert f"The deconvolution ends: 3 results not made: {', '.join(d.fsns)}" in said.out


@POSIX
def test_given_up_files_are_named_once_while_others_still_run(
    tmp_path, fake_slurm, pauses, monkeypatch, capsys
):
    make_root(datasets=("d1", "d2"), n_t=2)(tmp_path)
    data = [str(tmp_path / x) + "/" for x in ("d1", "d2")]
    (tmp_path / "logs").mkdir()
    refuse_task(monkeypatch, 1)
    # (the first file of the second dataset runs for some rounds, and makes no mask either)
    fake_slurm.set_job_states("1000_3", ["R"] * 6 + ["done"])
    waits = watch_rounds(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        D.decon_dataset(
            data, channel_patterns=["CamA_ch0"], psf_fullpaths=[str(tmp_path / "psf/PSF_CamA.tif")],
            xy_pixel_size=XY, dz=DZ, dz_psf=DZ, background=BG, parse_cluster=True, edge_erosion=2,
            job_log_dir=str(tmp_path / "logs"), max_trial_num=1, gpu_job=False,
        )  # fmt: skip
    assert len(waits) > 4 and fake_slurm.call_count("sbatch") == 1
    lost = [x for x in capsys.readouterr().err.splitlines() if "_eroded.zarr" in x]
    assert ["/d1/" in x for x in lost] == [True, False]
    assert lost[0].endswith("Slurm refuses its job.")
    assert lost[1].endswith("it made no result in 1 try.")


def test_local_files_are_not_tried_again_while_another_process_works(tmp_path, monkeypatch):
    from petakit5d.jobs import tasks

    d = DS(tmp_path, n_t=2)
    markers = [Path(d.out(f, ext=".tmp")) for f in d.fsns]
    markers[1].parent.mkdir()
    markers[1].touch()

    def hook(n):
        os.utime(markers[0], (1, 1))
        if n == 5:
            Path(d.out(d.fsns[1])).touch()

    waits, runs = watch_rounds(monkeypatch, hook), []
    monkeypatch.setattr(tasks, "run_record", runs.append)
    run_wrapper(d, max_trial_num=2)
    assert len(waits) == 5 and len(runs) == 2


def test_local_files_waiting_for_a_mask_end_once_the_first_file_s_tries_are_used_up(
    tmp_path, monkeypatch, capsys
):
    from petakit5d.jobs import tasks

    d = DS(tmp_path, n_t=3)
    marker = Path(d.out(d.fsns[0], ext=".tmp"))
    # (its own marker made older at each wait, so that it doesn't count as another process's)
    watch_rounds(monkeypatch, lambda n: os.utime(marker, (1, 1)))
    runs = []
    monkeypatch.setattr(tasks, "run_record", runs.append)
    run_wrapper(d, edge_erosion=2, max_trial_num=2)
    assert len(runs) == 2
    lost_mask(capsys.readouterr().err, d, "it made no result in 2 tries")


@POSIX
@pytest.mark.parametrize("clust", [True, False])
def test_files_waiting_for_the_mask_of_a_removed_file_are_given_up(
    tmp_path, fake_slurm, pauses, monkeypatch, capsys, clust
):
    d = DS(tmp_path, n_t=2)
    watch_rounds(monkeypatch)
    real = D._Loop.run

    def run(self, s):
        os.remove(d.raws[0])
        return real(self, s)

    monkeypatch.setattr(D._Loop, "run", run)
    (cluster if clust else run_wrapper)(d, edge_erosion=2, max_trial_num=2)
    assert fake_slurm.call_count("sbatch") == 0
    lost_mask(capsys.readouterr().err, d, "the file is not there any more")


def missed_looks(monkeypatch, path: str, misses) -> list[float]:
    """looks at a raw file fail while misses(time, number of the look) says so; the times of the
    failed ones"""
    real, looks, failed = D._exist, [], []
    path = slash_path(path)

    def exist(p):
        if p == path:
            looks.append(jfiles._clock())
            if misses(looks[-1], len(looks)):
                failed.append(looks[-1])
                return False
        return real(p)

    monkeypatch.setattr(D, "_exist", exist)
    return failed


@POSIX
def test_a_raw_file_missed_by_one_look_is_deconvolved(tmp_path, pauses, monkeypatch, capsys):
    d = DS(tmp_path, n_t=2)
    failed = missed_looks(monkeypatch, d.raws[1], lambda t, k: k == 1)
    waits = watch_rounds(monkeypatch)
    run_wrapper(d)
    assert failed and all(os.path.isfile(d.out(x)) for x in d.fsns)
    assert len(waits) == 1 and "is given up" not in capsys.readouterr().err


@POSIX
def test_two_missed_looks_apart_do_not_give_a_raw_file_up(
    tmp_path, fake_slurm, pauses, monkeypatch, capsys
):
    """the second file waits for the mask of the first, and the second look at it that fails comes
    150 s after the first, after the file was seen"""
    from petakit5d.io import write_zarr

    d = DS(tmp_path, n_t=2)
    failed = missed_looks(
        monkeypatch, d.raws[1], lambda t, k: k == 1 or (t >= 150 and len(failed) < 2)
    )
    fake_slurm.set_job_states("1000_1", ["R"] * 99, [])
    fake_slurm.set_job_states("1001_2", ["R", "done"], [d.out(d.fsns[1])])

    def hook(n):
        if n == 60:
            os.makedirs(d.data + "matlab_decon/Masks", exist_ok=True)
            mask = d.data + f"matlab_decon/Masks/{d.fsns[0]}_eroded.zarr"
            write_zarr(np.ones(IM, np.uint8), mask)
            Path(d.out(d.fsns[0])).touch()

    watch_rounds(monkeypatch, hook)
    cluster(d, edge_erosion=2)
    assert len(failed) == 2 and failed[1] - failed[0] > jfiles.LATE_FILE_TIME
    assert os.path.isfile(d.out(d.fsns[1])) and "is given up" not in capsys.readouterr().err


def test_missed_looks_a_long_round_apart_do_not_give_a_raw_file_up(
    tmp_path, pauses, monkeypatch, capsys
):
    """locally a round takes as long as its files: the two looks at the first file that fail are
    10 minutes apart, with none between them"""
    d = DS(tmp_path, n_t=2)
    failed = missed_looks(monkeypatch, d.raws[0], lambda t, k: k <= 2)
    from petakit5d.jobs import tasks

    real, clock = tasks.run_record, jfiles._clock
    took = []
    monkeypatch.setattr(jfiles, "_clock", lambda: clock() + sum(took))

    def run_record(record):
        took.append(600.0)
        return real(record)

    monkeypatch.setattr(tasks, "run_record", run_record)
    run_wrapper(d)
    assert len(failed) == 2 and failed[1] - failed[0] >= 600
    assert os.path.isfile(d.out(d.fsns[0])) and "given up" not in capsys.readouterr().err


@POSIX
@pytest.mark.parametrize("clust", [True, False])
@pytest.mark.parametrize("result", [True, False])
def test_removed_raw_files_are_given_up_with_one_warning(
    tmp_path, fake_slurm, pauses, monkeypatch, capsys, clust, result
):
    """two of three files are removed once the run has its list: with their results there nothing
    waits and nothing is said"""
    d = DS(tmp_path, n_t=3)
    waits = watch_rounds(monkeypatch)
    real = D._Loop.run
    fake_slurm.set_job_states("1000_3", ["R", "done"], [d.out(d.fsns[2])])

    def run(self, s):
        for k in (0, 1):
            os.remove(d.raws[k])
            if result:
                Path(d.out(d.fsns[k])).touch()
        return real(self, s)

    monkeypatch.setattr(D._Loop, "run", run)
    (cluster if clust else run_wrapper)(d)
    said = capsys.readouterr()
    lines = [x for x in said.err.splitlines() if "is given up" in x]
    assert os.path.isfile(d.out(d.fsns[2]))
    if result:
        assert not lines and sum(waits) < 10
        return
    assert jfiles.LATE_FILE_TIME <= sum(waits) <= jfiles.LATE_FILE_TIME + 30
    assert len(lines) == 1 and "2 files" in lines[0]
    assert all(os.path.basename(d.raws[k]) in lines[0] for k in (0, 1))
    assert "All output files" not in said.out


@POSIX
def test_a_removed_raw_file_whose_job_runs_is_waited_for(
    tmp_path, fake_slurm, pauses, monkeypatch, capsys
):
    d = DS(tmp_path, n_t=1)
    fake_slurm.set_job_states("1000_1", ["R"])

    def hook(n):
        if n == 2:
            os.remove(d.raws[0])
        if n == 60:
            Path(d.out(d.fsns[0])).touch()

    waits = watch_rounds(monkeypatch, hook)
    cluster(d)
    assert len(waits) == 60 and "is given up" not in capsys.readouterr().err


@POSIX
def test_a_mask_that_shows_up_late_is_used(tmp_path, fake_slurm, pauses, monkeypatch, capsys):
    """shared storage shows the mask 60 s after the first file's only job ended"""
    from petakit5d.io import write_zarr

    d = DS(tmp_path, n_t=2)
    mask = d.data + f"matlab_decon/Masks/{d.fsns[0]}_eroded.zarr"
    fake_slurm.set_job_states("1000_1", ["R", "done"], [d.out(d.fsns[0])])

    def hook(n):
        if n == 22:
            write_zarr(np.ones(IM, np.uint8), mask)

    watch_rounds(monkeypatch, hook)
    cluster(d, edge_erosion=2, max_trial_num=1)
    assert fake_slurm.call_count("sbatch") == 2, "the second file was not submitted"
    assert "is given up" not in capsys.readouterr().err


@POSIX
def test_a_late_result_of_an_earlier_try_stays_while_the_queued_last_try_makes_the_mask(
    tmp_path, fake_slurm, pauses, monkeypatch, capsys
):
    """the first try made its result without a mask, seen when the last try's job is queued: that
    job makes only the mask, and is waited for"""
    from petakit5d.io import write_zarr

    d = DS(tmp_path, n_t=2)
    out, mask = Path(d.out(d.fsns[0])), d.data + f"matlab_decon/Masks/{d.fsns[0]}_eroded.zarr"
    fake_slurm.set_job_states("1000_1", ["R", "done"])
    fake_slurm.set_job_states("1001_1", ["PD"] * 60 + ["R"] * 60 + ["done"])
    fake_slurm.set_job_states("1002_2", ["R", "done"], [d.out(d.fsns[1])])
    late = []

    def hook(n):
        if fake_slurm.call_count("sbatch") == 2:
            out.touch() if not late else None
            late.append(out.exists())
            if len(late) == 50:
                write_zarr(np.ones(IM, np.uint8), mask)

    watch_rounds(monkeypatch, hook)
    cluster(d, edge_erosion=2, max_trial_num=2)
    assert len(late) >= 50 and all(late), "the result was removed"
    assert fake_slurm.call_count("sbatch") == 3
    assert "is given up" not in capsys.readouterr().err


@POSIX
def test_a_last_try_s_result_stays_while_its_job_completes(
    tmp_path, fake_slurm, pauses, monkeypatch, capsys
):
    """(parity row DC9) the last try made a result without a mask, and Slurm still lists its job,
    as COMPLETING"""
    d = DS(tmp_path, n_t=2)
    out = Path(d.out(d.fsns[0]))
    fake_slurm.set_job_states("1000_1", ["R", *["CG"] * 30, "done"], [out])
    watch_rounds(monkeypatch)
    cluster(d, edge_erosion=2, max_trial_num=1)
    assert out.exists(), "the last try's result was removed"
    assert fake_slurm.call_count("sbatch") == 1
    lost_mask(capsys.readouterr().err, d, no_mask(1))


@POSIX
def test_each_absence_of_the_mask_is_counted_from_its_own_start(
    tmp_path, fake_slurm, pauses, monkeypatch
):
    """the refused first file's mask is there from 60 to 66 s (another call's) and again at 180 s:
    the second file's second try uses it"""
    from petakit5d.io import write_zarr

    d = DS(tmp_path, n_t=2)
    mask = d.data + f"matlab_decon/Masks/{d.fsns[0]}_eroded.zarr"
    refuse_task(monkeypatch, 1)
    fake_slurm.set_job_states("1000_2", ["R", "done"])
    fake_slurm.set_job_states("1001_2", ["R", "done"], [d.out(d.fsns[1])])

    def hook(n):
        if n in (20, 60):
            write_zarr(np.ones(IM, np.uint8), mask)
        if n == 22:
            shutil.rmtree(mask)

    watch_rounds(monkeypatch, hook)
    cluster(d, edge_erosion=2, max_trial_num=2)
    assert os.path.isfile(d.out(d.fsns[1]))


@POSIX
def test_a_mask_made_since_the_round_looked_is_used(tmp_path, fake_slurm, pauses, monkeypatch):
    """the last look before the give-up sees the mask"""
    from petakit5d.io import write_zarr

    d = DS(tmp_path, n_t=2)
    mask = d.data + f"matlab_decon/Masks/{d.fsns[0]}_eroded.zarr"
    refuse_task(monkeypatch, 1)
    fake_slurm.set_job_states("1000_2", ["R", "done"], [d.out(d.fsns[1])])
    looked, real = [], jfiles.batch_file_exist

    def look(paths, *a, **kw):
        if [os.path.normpath(p) for p in paths] == [os.path.normpath(mask)]:
            if jfiles._clock() in looked and not os.path.isdir(mask):
                # (the second look of a round)
                write_zarr(np.ones(IM, np.uint8), mask)
            looked.append(jfiles._clock())
        return real(paths, *a, **kw)

    monkeypatch.setattr(jfiles, "batch_file_exist", look)
    watch_rounds(monkeypatch)
    cluster(d, edge_erosion=2, max_trial_num=1)
    assert os.path.isfile(d.out(d.fsns[1])) and max(looked) >= jfiles.LATE_FILE_TIME


@POSIX
def test_a_file_whose_own_job_runs_is_not_given_up_when_the_mask_vanishes(
    tmp_path, fake_slurm, pauses, monkeypatch, capsys
):
    from petakit5d.io import write_zarr

    d = DS(tmp_path, n_t=2)
    mask = Path(d.data + f"matlab_decon/Masks/{d.fsns[0]}_eroded.zarr")
    mask.parent.mkdir(parents=True)
    write_zarr(np.ones(IM, np.uint8), str(mask))
    Path(d.out(d.fsns[0])).touch()
    out = Path(d.out(d.fsns[1]))
    fake_slurm.set_job_states("1000_2", ["R"])

    def hook(n):
        if n == 2:
            shutil.rmtree(mask)
        if n == 60:
            out.touch()

    waits = watch_rounds(monkeypatch, hook)
    cluster(d, edge_erosion=2, max_trial_num=1)
    assert len(waits) == 60 and out.is_file()
    said = capsys.readouterr()
    assert "is given up" not in said.err and "not made" not in said.out


@POSIX
def test_a_first_file_missed_by_one_look_is_deconvolved_after_all(
    tmp_path, fake_slurm, pauses, monkeypatch, capsys
):
    from petakit5d.io import write_zarr

    d = DS(tmp_path, n_t=2)
    mask = d.data + f"matlab_decon/Masks/{d.fsns[0]}_eroded.zarr"
    real, looks = D._exist, []

    def exist(path):
        if path == d.raws[0]:
            looks.append(path)
            return len(looks) > 2 and real(path)
        return real(path)

    monkeypatch.setattr(D, "_exist", exist)
    fake_slurm.set_job_states("1000_1", ["R", "done"], [d.out(d.fsns[0])])

    def hook(n):
        if fake_slurm.call_count("sbatch") == 1 and not os.path.isdir(mask):
            write_zarr(np.ones(IM, np.uint8), mask)

    watch_rounds(monkeypatch, hook)
    cluster(d, edge_erosion=2, max_trial_num=1)
    assert fake_slurm.call_count("sbatch") == 2
    assert "is given up" not in capsys.readouterr().err


@POSIX
def test_a_removed_file_whose_job_still_runs_can_make_its_mask(
    tmp_path, fake_slurm, pauses, monkeypatch, capsys
):
    from petakit5d.io import write_zarr

    d = DS(tmp_path, n_t=2)
    mask = d.data + f"matlab_decon/Masks/{d.fsns[0]}_eroded.zarr"
    fake_slurm.set_job_states("1000_1", ["R"])

    def hook(n):
        if n == 1:
            os.remove(d.raws[0])
        if n == 4:
            os.makedirs(os.path.dirname(mask), exist_ok=True)
            write_zarr(np.ones(IM, np.uint8), mask)
        if n == 6:
            Path(d.out(d.fsns[0])).touch()

    watch_rounds(monkeypatch, hook)
    cluster(d, edge_erosion=2, max_trial_num=1)
    assert fake_slurm.call_count("sbatch") == 2, "the second file was not submitted"
    assert "is given up" not in capsys.readouterr().err


@POSIX
def test_missed_looks_at_a_waiting_file_do_not_start_its_wait_for_the_mask_anew(
    tmp_path, pauses, monkeypatch, capsys
):
    """a look at the second file fails every other round; the first file's mask never comes"""
    from petakit5d.decon import file as FR

    monkeypatch.setattr(FR, "_save_mask", lambda *a: "")
    d = DS(tmp_path, n_t=2)
    first = Path(d.out(d.fsns[0], ext=".zarr"))
    first.mkdir(parents=True)
    failed = missed_looks(monkeypatch, d.raws[1], lambda t, k: t % 60 == 30)
    waits = watch_rounds(monkeypatch)
    run_wrapper(d, edge_erosion=2, save_zarr=True, max_trial_num=1)
    assert len(failed) >= 2 and sum(waits) <= jfiles.LATE_FILE_TIME + 60
    lost_mask(capsys.readouterr().err, d, no_mask(1))


@POSIX
@pytest.mark.parametrize("clust", [True, False])
def test_a_zarr_result_without_its_mask_gets_it_for_the_files_that_need_it(
    tmp_path, fake_slurm, pauses, monkeypatch, capsys, clust, request
):
    """an earlier run without erosion made the first time point's zarr result: MATLAB's delete
    leaves a folder, so its mask was never made, and the other files were given up"""
    d = DS(tmp_path, n_t=3)
    first = Path(d.out(d.fsns[0], ext=".zarr"))
    first.mkdir(parents=True)
    watch_rounds(monkeypatch)
    ran = request.getfixturevalue("jobs_run_here") if clust else None
    (cluster if clust else run_wrapper)(
        d, edge_erosion=2, decon_iter=2, max_trial_num=2, save_zarr=True
    )
    assert os.listdir(first) == [] and (not clust or len(ran) == 3)
    assert all(os.listdir(d.out(f, ext=".zarr")) for f in d.fsns[1:])
    assert "is given up" not in capsys.readouterr().err


@POSIX
@pytest.mark.parametrize("batch", [1, 2])
def test_a_first_file_missed_by_one_look_still_gets_its_mask(
    tmp_path, fake_slurm, pauses, monkeypatch, capsys, batch, jobs_run_here
):
    """its result is there, so nothing waits for the raw file; the file that needs the mask keeps
    the run going, and the next look sees the raw file"""
    d = DS(tmp_path, n_t=2)
    run_wrapper(d, decon_iter=2)
    os.remove(d.out(d.fsns[1]))
    if batch == 2:
        monkeypatch.setattr(
            single, "submit_single_job",
            lambda t, j, i, task_runner=True, r=single.submit_single_job, **kw: r(t, j, i, **kw),
        )  # fmt: skip
    missed_looks(monkeypatch, d.raws[0], lambda t, k: k == 1)
    watch_rounds(monkeypatch)
    cluster(d, edge_erosion=2, decon_iter=2, task_batch_num=batch)
    assert os.path.isfile(d.out(d.fsns[1])) and len(jobs_run_here) == 2
    assert "is given up" not in capsys.readouterr().err


@POSIX
@pytest.mark.parametrize("clust", [True, False])
def test_a_finished_dataset_whose_raw_files_were_deleted_needs_no_mask(
    tmp_path, fake_slurm, pauses, monkeypatch, capsys, clust
):
    """nothing waits, nothing is submitted, nothing is said"""
    d = DS(tmp_path, n_t=2)
    run_wrapper(d, decon_iter=2)
    monkeypatch.setattr(D, "_exist", lambda p, r=D._exist: p not in d.raws and r(p))
    waits = watch_rounds(monkeypatch)
    (cluster if clust else run_wrapper)(d, edge_erosion=2)
    assert waits == [] and fake_slurm.call_count("sbatch") == 0
    assert all(os.path.isfile(d.out(f)) for f in d.fsns) and capsys.readouterr().err == ""


@POSIX
def test_a_result_that_comes_without_its_mask_is_kept_after_the_last_try(
    tmp_path, fake_slurm, pauses, monkeypatch, capsys
):
    # (a file that its job sends to the large-file path makes no mask)
    d = DS(tmp_path, n_t=2)
    out = Path(d.out(d.fsns[0]))
    fake_slurm.set_job_states("1000_1", ["R", "done"], [out])
    fake_slurm.set_job_states("1001_1", ["R", "done"], [out])
    watch_rounds(monkeypatch)
    cluster(d, edge_erosion=2, max_trial_num=2)
    assert fake_slurm.call_count("sbatch") == 2 and out.is_file()
    said = capsys.readouterr()
    lost_mask(said.err, d, no_mask(2))
    assert f"The deconvolution ends: 1 result not made: {d.fsns[1]}" in said.out


@POSIX
def test_cluster_mode_waits_for_the_last_try(tmp_path, fake_slurm, monkeypatch):
    d = DS(tmp_path)
    fake_slurm.set_job_states("1000_1", ["PD", "R", "R", "done"])
    waits = []
    monkeypatch.setattr(jfiles, "wait_for_files", lambda g, t: waits.append(t) or False)
    cluster(d, max_trial_num=1)
    assert fake_slurm.call_count("sbatch") == 1, "The last try was submitted again."
    # (status checks; the call's end looks at the jobs of its task folders once more)
    assert sum(c.startswith("-j ") for c in fake_slurm.calls("squeue")) == 4
    assert len(waits) == 4


@POSIX
def test_cluster_mode_counts_a_last_try_that_ends_within_a_round(
    tmp_path, fake_slurm, monkeypatch, capsys
):
    # the job writes its result and ends between the round's listing and its squeue: the file is
    # done, not reported as not made
    d = DS(tmp_path)
    real = single.job_states

    def states(job_ids, task_ids):
        Path(d.out(d.fsns[0])).touch()
        return real(job_ids, task_ids)

    monkeypatch.setattr(single, "job_states", states)
    monkeypatch.setattr(jfiles, "wait_for_files", lambda g, t: False)
    cluster(d, max_trial_num=1)
    text = capsys.readouterr().out
    assert fake_slurm.call_count("sbatch") == 1
    assert "All output files (1 / 1) are finished!" in text and "not made" not in text


@POSIX
def test_cluster_mode_waits_for_the_last_try_of_a_job_of_several_files(
    tmp_path, fake_slurm, pauses, submitted
):
    d = DS(tmp_path, n_t=2)
    fake_slurm.set_job_states("1000_1", ["PD", "R", "R", "done"])
    cluster(d, max_trial_num=1, task_batch_num=2)
    assert fake_slurm.call_count("sbatch") == 1, "The last try was submitted again."
    checks = [c for c in fake_slurm.history() if c.startswith("squeue -j") and "1000_1" in c]
    assert len(checks) == 4, "The job was not checked until it ended."


@POSIX
def test_cluster_mode_wait_grows_with_unfinished_files(tmp_path, fake_slurm, monkeypatch):
    d = DS(tmp_path, n_t=20)
    waits = []
    monkeypatch.setattr(jfiles, "wait_for_files", lambda g, t: waits.append(t) or False)
    cluster(d, max_trial_num=2)
    assert fake_slurm.call_count("sbatch") == 40
    assert waits == pytest.approx([6.0, 6.0])


def _claim(logs: Path, i: int, job: str) -> None:
    for c in logs.glob(f"{single.POOL_PREFIX}*/claims"):
        try:
            os.symlink(f"{job}:othernode:5:1", c / f"t{i}")
        except FileExistsError:
            pass


@pytest.mark.skipif(
    not os.sys.platform.startswith("linux"), reason="Task runners run on Linux only."
)
@POSIX
def test_last_try_waits_for_a_task_runner_that_has_the_task(
    tmp_path, fake_slurm, monkeypatch, submitted
):
    d = DS(tmp_path, n_t=3)
    logs = tmp_path / "logs"
    logs.mkdir()
    outs = [d.out(f) for f in d.fsns]
    fake_slurm.set_job_states("1000_1", ["R", "done"], outs[:1])
    fake_slurm.set_job_states("1001_2", ["R", "R", "R", "R", "done"], outs[1:2])
    monkeypatch.setattr(jfiles, "_pause", lambda t: _claim(logs, 2, "1001_2"))
    cluster(d, logs, max_trial_num=1)
    assert fake_slurm.call_count("sbatch") == 3, "File 3 was submitted again."
    checks = [c for c in fake_slurm.history() if c.startswith("squeue") and "1001_2" in c]
    assert len(checks) >= 5, "The wrapper did not wait for the job that had file 3."
    assert not list(logs.glob(f"{single.POOL_PREFIX}*")), "The pool is still there."


@pytest.mark.skipif(
    not os.sys.platform.startswith("linux"), reason="Task runners run on Linux only."
)
@POSIX
def test_files_of_a_job_wait_for_a_task_runner_that_has_them(
    tmp_path, fake_slurm, monkeypatch, submitted
):
    d = DS(tmp_path, n_t=6)
    logs = tmp_path / "logs"
    logs.mkdir()
    outs = [d.out(f) for f in d.fsns]
    fake_slurm.set_job_states("1000_1", ["R", "done"], outs[0:2])
    fake_slurm.set_job_states("1001_3", ["R", "R", "R", "R", "done"], outs[2:4])
    monkeypatch.setattr(jfiles, "_pause", lambda t: _claim(logs, 2, "1001_3"))
    cluster(
        d, logs, gpu_job=True, task_batch_num=2, max_trial_num=2,
        gpu_config_file=gpu_config(tmp_path),
    )  # fmt: skip
    cmds = fake_slurm.history()
    submits = [i for i, c in enumerate(cmds) if c.startswith("sbatch")]
    assert len(submits) == 5
    running = [i for i, c in enumerate(cmds) if c.startswith("squeue") and "1001_3" in c]
    assert len(running) >= 5
    assert submits[3] > running[4], "Files were submitted again while the job that had them ran."
    assert single.POOL_PREFIX not in cmds[submits[0]], "The first job of its kind has task runners."
    assert all(single.POOL_PREFIX in cmds[i] for i in submits[1:3]), (
        "The pool jobs have no runners."
    )
    assert not any(single.POOL_PREFIX in cmds[i] for i in submits[3:]), "Resubmitted with runners."


@POSIX
@pytest.mark.parametrize(
    "case", [({"minCPUNum": 1}, True, 4), ({"minCPUNum": 8}, True, 8), ({}, False, 24)]
)
def test_gpu_jobs_take_at_most_four_cpus(tmp_path, fake_slurm, case):
    over, gpu, cpus = case
    d = DS(tmp_path, n_t=2)
    cluster(
        d, gpu_job=gpu, gpu_config_file=gpu_config(tmp_path, **over), cpus_per_task=24,
        max_trial_num=1,
    )  # fmt: skip
    assert cpus_of(fake_slurm) == [cpus, cpus]


@POSIX
def test_gpu_jobs_take_several_files_with_the_same_settings(tmp_path, fake_slurm, submitted):
    """and the jobs give the results of one file at a time (run here on the CPU)"""
    from petakit5d.jobs.tasks import run_record

    d = DS(tmp_path, cams=("A", "B"), n_t=3, sigmas={"B": (3.0, 2.5)})
    cluster(
        d, decon_iter=3, gpu_job=True, result_dir_name="decon_jobs",
        gpu_config_file=gpu_config(tmp_path), task_batch_num=2, max_trial_num=1,
    )  # fmt: skip
    assert job_files(submitted) == [d.fsns[0:2], d.fsns[2:3], d.fsns[3:5], d.fsns[5:6]]
    tasks = submitted
    assert all(t["kwargs"]["gpu_job"] is True for t in tasks)
    for t in tasks:
        t["kwargs"]["gpu_job"] = False
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_record(t)
    run_wrapper(d, decon_iter=3, result_dir_name="decon_local")
    for f in d.fsns:
        np.testing.assert_array_equal(
            _read(d.out(f, "decon_jobs")), _read(d.out(f, "decon_local")), err_msg=f
        )


@POSIX
def test_running_job_is_not_submitted_again(tmp_path, fake_slurm, pauses, submitted):
    d = DS(tmp_path, n_t=2)
    fake_slurm.set_job_states("1000_1", ["R", "R", "done"])
    cluster(
        d, gpu_job=True, task_batch_num=2, max_trial_num=2, gpu_config_file=gpu_config(tmp_path)
    )
    assert job_files(submitted) == [d.fsns, d.fsns[0:1], d.fsns[1:2]]
    assert sum(c.startswith("-j ") and "1000_1" in c for c in fake_slurm.calls("squeue")) == 3


@POSIX
def test_retried_files_get_a_job_each(tmp_path, fake_slurm, pauses, submitted):
    d = DS(tmp_path, n_t=2)
    cluster(
        d, gpu_job=True, task_batch_num=2, max_trial_num=2, gpu_config_file=gpu_config(tmp_path)
    )
    assert job_files(submitted) == [d.fsns, d.fsns[0:1], d.fsns[1:2]]


@POSIX
def test_files_of_a_job_that_just_ended_are_looked_at_again(
    tmp_path, fake_slurm, pauses, monkeypatch, submitted
):
    """(jobs of several files) the round's listing missed the results (a folder listed before
    another node's job made them); the job is gone at the round's query, and the files are
    listed again before they are submitted again"""
    d = DS(tmp_path, n_t=2)
    fake_slurm.set_job_states("1000_1", ["R", "done"], [d.out(f) for f in d.fsns])
    real = D._listing
    calls = [0]

    def listing(folder):
        calls[0] += 1
        return set() if calls[0] <= 3 else real(folder)

    monkeypatch.setattr(D, "_listing", listing)
    # (and a look by name misses them too, as on NFS)
    exist = D._exist
    monkeypatch.setattr(D, "_exist", lambda p: "/matlab_decon/" not in p and exist(p))
    cluster(
        d, gpu_job=True, task_batch_num=2, max_trial_num=2, gpu_config_file=gpu_config(tmp_path)
    )
    assert job_files(submitted) == [d.fsns], "Finished files were submitted again."


@POSIX
def test_the_job_log_names_come_from_the_last_dataset(tmp_path, fake_slurm, pauses):
    """(MATLAB's checkSlurmCluster after the loop) a job log folder that doesn't exist is
    replaced by the last dataset's job_logs"""
    d = DS(tmp_path / "a")
    d2 = DS(tmp_path / "b")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        D.decon_dataset(
            [d.data, d2.data], channel_patterns=d.channels, psf_fullpaths=d.psfs,
            xy_pixel_size=XY, dz=DZ, dz_psf=DZ, background=BG, parse_cluster=True,
            max_trial_num=1, job_log_dir=str(tmp_path / "none"), gpu_job=False,
        )  # fmt: skip
    cmds = fake_slurm.calls("sbatch")
    assert len(cmds) == 2
    assert all(f" -o {tmp_path}/b/data/job_logs/" in c for c in cmds)


def test_each_dataset_erodes_by_its_own_first_time_point(tmp_path):
    from petakit5d.decon.erosion import decon_mask_edge_erosion

    make_root(datasets=("d1", "d2"), n_t=2, zero_cols=True)(tmp_path)
    data = [str(tmp_path / x) + "/" for x in ("d1", "d2")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        D.decon_dataset(
            data, channel_patterns=["CamA_ch0"], psf_fullpaths=[str(tmp_path / "psf/PSF_CamA.tif")],
            xy_pixel_size=XY, dz=DZ, dz_psf=DZ, background=BG, parse_cluster=False, decon_iter=2,
            edge_erosion=2, gpu_job=False,
        )  # fmt: skip
    for p in data:
        mask = _read(p + f"matlab_decon/Masks/{fsn('A', 0)}_eroded.zarr") > 0
        raw = _read(p + fsn("A", 0) + ".tif")
        np.testing.assert_array_equal(mask, decon_mask_edge_erosion(raw > 0, 2))
        for t in range(2):
            assert np.count_nonzero(_read(p + f"matlab_decon/{fsn('A', t)}.tif")[~mask]) == 0


@POSIX
def test_files_of_different_sizes_go_to_different_jobs(tmp_path, fake_slurm, pauses, submitted):
    d = DS(tmp_path, n_t=3)
    write_tiff(d.raws[1], _read(d.raws[1])[:-4])
    cluster(
        d, gpu_job=True, task_batch_num=3, max_trial_num=1, gpu_config_file=gpu_config(tmp_path)
    )
    assert job_files(submitted) == [[d.fsns[0], d.fsns[2]], [d.fsns[1]]]


@POSIX
def test_gpu_jobs_take_up_to_eight_files_while_there_are_sixteen_jobs(
    tmp_path, fake_slurm, pauses, submitted
):
    d = DS(tmp_path, n_t=40)
    cluster(d, gpu_job=True, max_trial_num=1, gpu_config_file=gpu_config(tmp_path))
    assert [len(f) for f in job_files(submitted)] == [2] * 20


@POSIX
def test_omw_back_projector_is_made_once_before_the_jobs(tmp_path, fake_slurm, pauses):
    from petakit5d.decon.backprojector import generate_backprojector

    d = DS(tmp_path / "a", n_t=2)
    d2 = DS(tmp_path / "b")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logs = tmp_path / "logs"
        logs.mkdir()
        D.decon_dataset(
            [d.data, d2.data], channel_patterns=d.channels, psf_fullpaths=d.psfs, xy_pixel_size=XY,
            dz=DZ, dz_psf=DZ, background=BG, rl_method="omw", decon_iter=2, wiener_alpha=0.005,
            otf_cum_thresh=0.9, skewed=False, parse_cluster=True, gpu_job=True, max_trial_num=1,
            gpu_config_file=gpu_config(tmp_path), job_log_dir=str(logs),
        )  # fmt: skip
    for data in (d.data, d2.data):
        pg = data + "matlab_decon/psfgen/PSF_CamA"
        bp = pg + "_back_projector_alpha_0.005000_otf_cum_thresh_0.900000.tif"
        assert os.path.isfile(bp), "The wrapper did not make the back projector."
        r = generate_backprojector(
            _read(pg + "_omw.tif"), 0.005, False, 0.9, hann_win_bounds=(0.8, 1)
        )
        np.testing.assert_array_equal(_read(bp), r.b_omw)
        assert os.path.isfile(pg + "_OTF.tif")
        assert os.path.isfile(pg + "_OTF_mask_otf_cum_thresh_0.900000.tif")
        assert not os.path.exists(bp[:-4] + "_figure.png")


@POSIX
def test_omw_back_projector_of_other_bounds_is_copied_by_its_name(tmp_path, fake_slurm, pauses):
    """(MATLAB: omwBackProjectorOfOtherBoundsIsCopiedByItsName) the back projector of bounds
    other than the default has them in its name, and the wrapper copies it to the other
    datasets by the name it got"""
    from petakit5d.decon.backprojector import generate_backprojector

    d = DS(tmp_path / "a")
    d2 = DS(tmp_path / "b")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        logs = tmp_path / "logs"
        logs.mkdir()
        D.decon_dataset(
            [d.data, d2.data], channel_patterns=d.channels, psf_fullpaths=d.psfs, xy_pixel_size=XY,
            dz=DZ, dz_psf=DZ, background=BG, rl_method="omw", decon_iter=2, wiener_alpha=0.005,
            otf_cum_thresh=0.9, hann_win_bounds=(0.5, 0.9), skewed=False, parse_cluster=True,
            gpu_job=True, max_trial_num=1, gpu_config_file=gpu_config(tmp_path),
            job_log_dir=str(logs),
        )  # fmt: skip
    for data in (d.data, d2.data):
        pg = data + "matlab_decon/psfgen/PSF_CamA"
        bp = pg + (
            "_back_projector_alpha_0.005000_otf_cum_thresh_0.900000_hann_win_bounds_0.500000_"
            "0.900000.tif"
        )
        assert os.path.isfile(bp), "The back projector of the bounds is missing."
        assert not os.path.exists(pg + "_back_projector_alpha_0.005000_otf_cum_thresh_0.900000.tif")
        r = generate_backprojector(
            _read(pg + "_omw.tif"), 0.005, False, 0.9, hann_win_bounds=(0.5, 0.9)
        )
        np.testing.assert_array_equal(_read(bp), r.b_omw)


@POSIX
def test_the_premade_back_projector_gets_the_jobs_values(tmp_path, fake_slurm, pauses, monkeypatch):
    """the master makes the back projector with the values the jobs get from the function
    string (%.20f of alpha and threshold, mat2str of the bounds): a small alpha is rounded"""
    from petakit5d.core.text import through_text
    from petakit5d.decon import backprojector

    seen = []
    monkeypatch.setattr(
        backprojector,
        "omw_backprojector_files",
        lambda *a, **kw: seen.append(a) or backprojector.BackProjectorFiles(np.zeros(0), []),
    )
    d = DS(tmp_path)
    alpha, thresh = 1.2345678901234567e-5, 0.8812345678901234567
    cluster(
        d, rl_method="omw", wiener_alpha=alpha, otf_cum_thresh=thresh, skewed=False,
        hann_win_bounds=(0.81234567890123456, 1.0), gpu_job=True, max_trial_num=1,
        gpu_config_file=gpu_config(tmp_path),
    )  # fmt: skip
    (a,) = seen
    assert a[3] == float(through_text(alpha, "%.20f")) != alpha
    assert a[4] == float(through_text(thresh, "%.20f"))
    assert a[6] == [0.812345678901235, 1] and a[8] is False


@POSIX
def test_a_job_of_several_files_gets_all_its_files(tmp_path, fake_slurm, pauses, submitted):
    """(MATLAB: compiledJobGetsAllFilesOfItsBatch) the task record holds the batch's files and
    the job's settings"""
    d = DS(tmp_path, n_t=2)
    cluster(
        d, gpu_job=True, mcc_mode=True, task_batch_num=2, max_trial_num=1,
        gpu_config_file=gpu_config(tmp_path),
    )  # fmt: skip
    (t,) = submitted
    assert t["func"] == D.FRAME_FUNC
    assert t["kwargs"]["frame_fullpaths"] == d.raws
    assert t["kwargs"]["gpu_job"] is True and t["kwargs"]["mcc_mode"] is True


@POSIX
def test_cluster_jobs_get_the_values_of_the_local_mode(
    tmp_path, fake_slurm, pauses, monkeypatch, submitted
):
    """the same function string, so the same values, in both modes"""
    from petakit5d.jobs import tasks

    d = DS(tmp_path)
    seen = []
    real = tasks.run_record
    monkeypatch.setattr(tasks, "run_record", lambda rec: seen.append(rec) or real(rec))
    run_wrapper(d, decon_iter=1, xy_pixel_size=0.10812345678901234, background=99.123456789)
    monkeypatch.setattr(tasks, "run_record", real)
    cluster(
        d, decon_iter=1, xy_pixel_size=0.10812345678901234, background=99.123456789,
        result_dir_name="decon_c", max_trial_num=1,
    )  # fmt: skip
    (job,) = submitted
    local = seen[0]["kwargs"]
    assert job["kwargs"]["xy_pixel_size"] == local["xy_pixel_size"] == 0.1081234568
    assert job["kwargs"]["background"] == local["background"] == 99.12346
    diff = {k for k in local if local[k] != job["kwargs"][k]}
    assert diff == {"decon_path", "parse_cluster", "uuid"}


@POSIX
def test_cluster_jobs_ask_for_the_memory_of_the_file(tmp_path, fake_slurm, pauses):
    """10 x 4 bytes per voxel: here a config with 1 GB per CPU and a 2 G-voxel header"""
    from petakit5d.io import create_zarr

    d = DS(tmp_path, zarr=True)
    cfg = tmp_path / "cpu.json"
    cfg.write_text(json.dumps({"MemPerCPU": 1, "maxCPUNum": 128}))
    import shutil

    shutil.rmtree(d.raws[0])
    create_zarr(d.raws[0], data_size=(512, 1024, 1024), block_size=(256, 256, 256), dtype="uint16")
    cluster(d, zarr_file=True, config_file=str(cfg), max_trial_num=1)
    assert cpus_of(fake_slurm) == [math.ceil(512 * 1024 * 1024 * 4 / 2**30 * 10)]


@POSIX
def test_cluster_mode_without_slurm_runs_here(tmp_path):
    d = DS(tmp_path)
    with pytest.warns(UserWarning, match="slurm-based computing cluster is not exist"):
        D.decon_dataset(
            [d.data], channel_patterns=d.channels, psf_fullpaths=d.psfs, xy_pixel_size=XY, dz=DZ,
            dz_psf=DZ, background=BG, decon_iter=1, parse_cluster=True, gpu_job=False,
        )  # fmt: skip
    assert os.path.isfile(d.out(d.fsns[0]))


# ---------------------------------------------------------------------------------------------
# in-place large files (the controllers; R07's functions)
# ---------------------------------------------------------------------------------------------


@POSIX
@pytest.mark.parametrize(
    "case",
    [
        (False, True, None, 4, 4),
        (False, True, "masterCompute", 4, 4),
        (False, False, None, 4, 4),
        (False, False, "coordinatorCompute", 4, 1),
        (True, True, None, 2, 1),
        (True, False, None, 2, 1),
    ],
)
def test_in_place_controllers_ask_for_what_they_hold(
    tmp_path, fake_slurm, case, monkeypatch, submitted
):
    """(MATLAB: largeFileInPlaceControllersAskForWhatTheyHold, the sbatch line) a 34 G-voxel
    header; the controller's CPUs (a block job's, whatever masterCompute is, unless the config's
    coordinatorCompute is false or it is a GPU job), its masterCompute and its nice"""
    import shutil

    from petakit5d.io import create_zarr
    from petakit5d.jobs import coordinator

    gpu, mc, cfg, cpus_task, cpus = case
    d = DS(tmp_path, zarr=True)
    shutil.rmtree(d.raws[0])
    create_zarr(d.raws[0], data_size=(2048, 4096, 4096), block_size=(256, 256, 256), dtype="uint16")
    if cfg:
        off, cfg = cfg, tmp_path / "cpu_config.json"
        cfg.write_text(f'{{"{off}": false}}')
    monkeypatch.setattr(coordinator, "coordinator_nice", lambda slurm=None: 1000)
    monkeypatch.setattr(jfiles, "wait_for_files", lambda g, t: False)
    cluster(
        d, zarr_file=True, save_zarr=True, large_file=True, large_method="inplace",
        gpu_job=gpu, master_compute=mc, config_file=str(cfg or ""), cpus_per_task=cpus_task,
        max_trial_num=1,
    )  # fmt: skip
    lines = fake_slurm.calls("sbatch")
    assert len(lines) == 1
    assert cpus_of(fake_slurm) == [cpus]
    (t,) = submitted
    assert t["kwargs"].get("master_compute", True) is mc
    assert t["kwargs"]["job_log_dir"] == str(tmp_path / "logs")
    assert " --nice=1000 " in lines[0], "The controller did not go before its blocks."


@POSIX
def test_cluster_mode_waits_for_a_controller_of_another_call(
    tmp_path, fake_slurm, monkeypatch, submitted
):
    """a writer record of another uuid whose job is running: no controller is submitted"""
    from petakit5d.jobs import writers

    d = DS(tmp_path, zarr=True)
    result = d.out(d.fsns[0], ext=".zarr")
    fake_slurm.set_job_states("777_1", ["R"])
    monkeypatch.setattr(
        writers, "live", lambda r, u: ["777_1:othernode:5"] if not os.path.isdir(result) else []
    )
    n = [0]

    def wait(groups, t):
        n[0] += 1
        if n[0] == 2:
            os.makedirs(result)
        return False

    monkeypatch.setattr(jfiles, "wait_for_files", wait)
    cluster(
        d, zarr_file=True, save_zarr=True, large_file=True, large_method="inplace",
        batch_size=(64, 64, 64), block_size=(16, 16, 16), max_trial_num=1,
    )  # fmt: skip
    assert fake_slurm.call_count("sbatch") == 0
