"""SIM reconstruction (petakit5d.sim, task C06) against MATLAB R2024b's ``third_parties/sim3D``:
sim_PSFtoOTF_gen, simRecon, simReconFrame, deskewPhasesFrame, separatePhases and
combinePhases, on synthetic 5-phase lattice data with a known pattern (``sim.synthetic``: beads
under a lattice of period 1.2021 um along y, a bead image as the PSF), through the MATLAB-name
layer; the 2020 lattice SIM data of the demo data (``sim3D_demo_data``: 5 and 3 phases) with
the settings verified against the original 2020 workflow (C06's report); and GPU cases (MATLAB's
gpuArray path against CuPy's).

The dataset wrappers fail in today's MATLAB (``cpuOnlyNodes``, which the job framework no longer
takes): reference-only cases record that error; the port runs them, tested here in local mode.

Tolerances: docs/parity/sim.md (proposed rows R1 to R6).
"""

from __future__ import annotations

import os
import re
import shutil
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from petakit5d import matlab
from petakit5d.core.arrays import to_matlab
from petakit5d.sim import synthetic
from petakit5d.sim.recon import SimError, SimWarning
from petakit5d.testing import oracle
from petakit5d.testing.cases import Case, Data, In, InPath, Tree, Value, mcell
from petakit5d.testing.compare import tol, tree

# tolerances (docs/parity/sim.md, proposed)
R4_OTF = tol(
    reason="proposed (C06, R4): the OTF (single phase ramps, the fit's sums)",
    rel_max=1e-5,
    rel_l2=1e-5,
)
R5_RECON = tol(
    reason="proposed (C06, R5): the reconstruction on the CPU", rel_max=2e-4, rel_l2=1e-4
)
R6_GPU = tol(
    reason="proposed (C06, R6): the reconstruction on a GPU (CuPy against gpuArray)",
    rel_max=1e-4,
    rel_l2=5e-5,
)
ERRORS = (SimError, ValueError, IndexError, OSError)

SHAPE = (10, 36, 32)  # (z, y, x) of one phase
PSF_SHAPE = (11, 32, 30)
BEADS = [
    (2.5, 8.2, 7.1, 900.0), (4.0, 17.3, 21.6, 1400.0), (6.2, 25.4, 9.8, 1100.0),
    (7.7, 12.6, 26.3, 800.0), (3.3, 29.1, 17.2, 1250.0), (5.1, 5.9, 15.4, 700.0),
    (8.4, 21.7, 4.6, 1000.0), (1.6, 14.4, 12.9, 1300.0),
]  # fmt: skip


def data_m(dtype=np.uint16, shape=SHAPE, nphases=5, **kw) -> np.ndarray:
    """the raw phases in MATLAB's form (y, x, pages)"""
    return to_matlab(synthetic.phase_stack(shape, BEADS, nphases=nphases, dtype=dtype, **kw))


def psf_m(nphases=5, **kw) -> np.ndarray:
    return to_matlab(synthetic.phase_psf(PSF_SHAPE, nphases=nphases, **kw))


def write_tif(path, matlab_form):
    from petakit5d.core.arrays import from_matlab
    from petakit5d.testing.synth import write_tiff

    write_tiff(path, from_matlab(matlab_form))


def frame_tree(*, data=None, psf=True, existing=False):
    def make(folder):
        folder = Path(folder)
        write_tif(folder / "data.tif", data_m() if data is None else data())
        if psf:
            write_tif(folder / "psf.tif", psf_m())
        if existing:
            (folder / "sim_recon").mkdir()
            write_tif(
                folder / "sim_recon" / "data_recon.tif", np.ones((4, 4, 2), np.float32, order="F")
            )

    return make


# ---------------------------------------------------------------------------------------------
# sim_PSFtoOTF_gen and simRecon
# ---------------------------------------------------------------------------------------------


def py_otf(psf, *opts):
    return matlab.sim_PSFtoOTF_gen(psf, "useGPU", False, *opts)


_RECON = (
    "otf = sim_PSFtoOTF_gen(in{1}, 'useGPU', false, 'gpuPrecision', 'single', in{3}{:}); "
    "out = {simRecon(in{2}, otf, 'useGPU', false, in{3}{:}, in{4:end})};"
)


def py_recon(psf, data, common, *opts):
    otf = matlab.sim_PSFtoOTF_gen(psf, "useGPU", False, "gpuPrecision", "single", *common)
    return matlab.simRecon(data, otf, "useGPU", False, *common, *opts)


def _recon_cases() -> list[Case]:
    psf = {"psf": Value(psf_m)}
    cs = [
        Case("otf.single", matlab="sim_PSFtoOTF_gen",
             args=[In("psf"), "useGPU", False, "gpuPrecision", "single"],
             python=lambda psf, *a: py_otf(psf, *a[2:]), inputs=psf, compare=R4_OTF),
        Case("otf.double", matlab="sim_PSFtoOTF_gen", args=[In("psf"), "useGPU", False],
             python=lambda psf, *a: py_otf(psf), inputs=psf, compare=R4_OTF),
        Case("otf.save_fails", matlab="sim_PSFtoOTF_gen",
             args=[In("psf"), "useGPU", False, "saveOTF", True],
             python=lambda psf, *a: py_otf(psf, "saveOTF", True), inputs=psf,
             expect_error=True, py_error=ERRORS),
    ]  # fmt: skip
    three = ["nphases", 3, "norders", 3, "lattice_period", 0.52932, "phase_step", 0.170]
    for cid, common, opts, make in [
        ("recon.defaults", [], [], lambda: data_m()),
        ("recon.frame_defaults", [], ["perdecomp", False, "edgeTaper", False], lambda: data_m()),
        ("recon.wver0", [], ["wVer", 0], lambda: data_m()),
        ("recon.double", [], ["gpuPrecision", "double"], lambda: data_m()),
        ("recon.no_apodize", [], ["apodize", False], lambda: data_m()),
        ("recon.single_input", [], [], lambda: data_m(np.float32)),
        # signed integers: the background subtraction sets the negative values to 0 (Y05)
        ("recon.int16", [], [], lambda: data_m(np.int16)),
        ("recon.3beam", [], ["islattice", False], lambda: data_m()),
        # 20 planes: the zero order's mask (the third order's, MATLAB's quirk) is axially
        # smaller than the first orders' on this grid
        ("recon.3beam.20planes", [], ["islattice", False], lambda: data_m(shape=(20, 36, 32))),
        ("recon.3phase", three, ["NA_ext", 0.3],
         lambda: data_m(nphases=3, lattice_period=0.52932, phase_step=0.170, order_amps=(0.45,),
                        order_sigmas=(0.9,))),
    ]:  # fmt: skip
        psf_make = (
            (
                lambda: psf_m(
                    3,
                    lattice_period=0.52932,
                    phase_step=0.170,
                    order_amps=(0.45,),
                    order_sigmas=(0.9,),
                )
            )
            if common
            else psf_m
        )
        cs.append(
            Case(
                cid,
                code=_RECON,
                args=[In("psf"), In("data"), mcell(*common), *opts],
                python=py_recon,
                py_args=[In("psf"), In("data"), list(common), *opts],
                inputs={"psf": Value(psf_make), "data": Value(make)},
                compare=R5_RECON,
            )
        )
    for cid, make, opts in [
        ("recon.nz_not_whole", lambda: data_m()[:, :, :-1], []),
        ("recon.two_orders", lambda: data_m(), ["norders", 2]),
        ("recon.wver2_fails", lambda: data_m(), ["wVer", 2, "perdecomp", False]),
    ]:
        cs.append(
            Case(
                cid,
                code=_RECON,
                args=[In("psf"), In("data"), mcell(), *opts],
                python=py_recon,
                py_args=[In("psf"), In("data"), [], *opts],
                inputs={"psf": Value(psf_m), "data": Value(make)},
                expect_error=True,
                py_error=ERRORS,
            )
        )
    return cs


# ---------------------------------------------------------------------------------------------
# simReconFrame, deskewPhasesFrame, separatePhases, combinePhases
# ---------------------------------------------------------------------------------------------

_FRAME = "simReconFrame([in{1}, in{2}], [in{1}, 'psf.tif'], 'useGPU', false, in{3:end}); out = {};"
_RECON_TREE = tree(per_file={"*.tif": R5_RECON})


def py_frame(d, name, *opts):
    matlab.simReconFrame(d + name, d + "psf.tif", "useGPU", False, *opts)
    return []


def py_phases(d):
    matlab.separatePhases(d + "data.tif")
    matlab.combinePhases(d + "data.tif")
    return []


def _frame_cases() -> list[Case]:
    cs = []
    for cid, opts, make in [
        ("frame.psf", [], frame_tree()),
        ("frame.16bit", ["Save16bit", True], frame_tree()),
        ("frame.test_call", ["perdecomp", True, "edgeTaper", True, "DS", True], frame_tree()),
        ("frame.erode_after", ["EdgeErosion", 2], frame_tree()),
        ("frame.erode_before_mask", ["EdgeErosion", 2, "ErodeBefore", True, "ErodeAfter", False,
                                     "SaveMaskfile", True], frame_tree()),
        ("frame.chunks", ["ChunkSize", [20, 18, 6], "Overlap", 4], frame_tree()),
        # odd chunks in y (15 voxels): every chunk widened, the first at its end, the others at
        # their start
        ("frame.odd_chunks", ["ChunkSize", [8, 11, 6], "Overlap", 4], frame_tree()),
        ("frame.flip", ["flipZstack", True], frame_tree()),
        ("frame.blank_chunks", ["occThresh", 1.5], frame_tree()),
        ("frame.existing", [], frame_tree(existing=True)),
    ]:  # fmt: skip
        cs.append(
            Case(
                cid,
                code=_FRAME,
                args=[InPath("d"), "data.tif", *opts],
                nargout=0,
                python=py_frame,
                inputs={"d": Tree(make, "d")},
                tree=_RECON_TREE,
            )
        )
    cs.append(
        Case(
            "frame.missing",
            code=_FRAME,
            args=[InPath("d"), "nothing.tif"],
            nargout=0,
            python=py_frame,
            inputs={"d": Tree(frame_tree(), "d")},
            tree=_RECON_TREE,
        )
    )
    # an odd height (35) in one chunk: the chunk widened to 36 ends past the image, MATLAB's
    # index error outside its try (Y05)
    cs.append(
        Case(
            "frame.odd_one_chunk",
            code=_FRAME,
            args=[InPath("d"), "data.tif"],
            nargout=0,
            python=py_frame,
            inputs={"d": Tree(frame_tree(data=lambda: data_m(shape=(10, 35, 32))), "d")},
            expect_error="MATLAB:badsubscript",
            py_error=ERRORS,
        )
    )
    cs.append(
        Case(
            "frame.no_otf",
            code="simReconFrame([in{1}, 'data.tif'], [], 'useGPU', false); out = {};",
            args=[InPath("d")],
            nargout=0,
            python=lambda d: matlab.simReconFrame(d + "data.tif", None, "useGPU", False),
            inputs={"d": Tree(frame_tree(), "d")},
            expect_error=True,
            py_error=ERRORS,
        )
    )
    for cid, opts in [
        ("deskew.ds", ["Rotate", False]),
        ("deskew.ds.16bit", ["Rotate", False, "Save16bit", True]),
        ("deskew.ds.forward", ["Reverse", False]),
        ("deskew.dsr", ["Rotate", True]),
    ]:
        cs.append(
            Case(
                cid,
                code="deskewPhasesFrame([in{1}, 'data.tif'], 0.108, 0.3, 'SkewAngle', 32.45, "
                "in{2:end}); out = {};",
                args=[InPath("d"), *opts],
                nargout=0,
                python=lambda d, *o: matlab.deskewPhasesFrame(
                    d + "data.tif", 0.108, 0.3, "SkewAngle", 32.45, *o
                ),
                inputs={"d": Tree(frame_tree(psf=False), "d")},
            )
        )
    cs.append(
        Case(
            "phases.separate_combine",
            code="separatePhases([in{1}, 'data.tif']); combinePhases([in{1}, 'data.tif']); "
            "out = {};",
            args=[InPath("d")],
            nargout=0,
            python=py_phases,
            inputs={"d": Tree(frame_tree(psf=False), "d")},
        )
    )
    return cs


# ---------------------------------------------------------------------------------------------
# the dataset wrappers in MATLAB: their error (reference only)
# ---------------------------------------------------------------------------------------------


def _wrapper_cases() -> list[Case]:
    return [
        Case(
            "wrapper.recon_fails_in_matlab",
            code="simRecon_data_wrapper(in{1}, {[in{1}, 'psf.tif']}, 'ChannelPatterns', {'data'}, "
            "'parseCluster', false, 'useGPU', false); out = {};",
            args=[InPath("d")],
            nargout=0,
            python=None,
            inputs={"d": Tree(frame_tree(), "d")},
            expect_error="MATLAB:InputParser:UnmatchedParameter",
        ),
        Case(
            "wrapper.deskew_fails_in_matlab",
            code="deskewPhases_data_wrapper(in{1}, 0.108, 0.3, 'ChannelPatterns', {'data'}, "
            "'parseCluster', false); out = {};",
            args=[InPath("d")],
            nargout=0,
            python=None,
            inputs={"d": Tree(frame_tree(psf=False), "d")},
            expect_error="MATLAB:InputParser:UnmatchedParameter",
        ),
        Case(
            "wrapper.rotate_fails_in_matlab",
            code="Rotate3D_data_wrapper(in{1}, 0.108, 0.3, 'ChannelPatterns', {'data'}, "
            "'parseCluster', false); out = {};",
            args=[InPath("d")],
            nargout=0,
            python=None,
            inputs={"d": Tree(frame_tree(psf=False), "d")},
            expect_error="MATLAB:InputParser:UnmatchedParameter",
        ),
    ]


# ---------------------------------------------------------------------------------------------
# the 2020 lattice SIM data (demo data), with the settings verified against the 2020 workflow
# ---------------------------------------------------------------------------------------------

_DEMO = "$PETAKIT5D_DEMO_DATA/sim3D_demo_data/"
_MARKS = ("slow",)


def py_real_frame(data, otf, *opts):
    matlab.simReconFrame(data, otf, *opts)
    return []


def py_real_frame_mat(data, otf_mat, *opts):
    from petakit5d.io.matfile import read_mat

    o = read_mat(otf_mat)
    otf = next(v for k, v in o.items() if not k.startswith("__"))
    matlab.simReconFrame(data, np.asarray(otf), *opts)
    return []


def _realdata_cases() -> list[Case]:
    d5 = {"data": Data(_DEMO + "Cell_5phase_small.tif", "Cell_5phase_small.tif"),
          "psf": Data(_DEMO + "PSF_5phase.tif", "PSF_5phase.tif")}  # fmt: skip
    d5m = {"data": Data(_DEMO + "Cell_5phase_small.tif", "Cell_5phase_small.tif"),
           "otf": Data(_DEMO + "PSF_5phas_OTF_normalized.mat", "otf.mat")}  # fmt: skip
    d3 = {"data": Data(_DEMO + "Cell_3phase.tif", "Cell_3phase.tif"),
          "psf": Data(_DEMO + "PSF_3phase.tif", "PSF_3phase.tif")}  # fmt: skip
    three = ["nphases", 3, "norders", 3, "lattice_period", 0.52932, "phase_step", 0.170,
             "pxl_dim_data", [0.11, 0.11, 0.2], "pxl_dim_PSF", [0.11, 0.11, 0.1],
             "NA_ext", 0.3]  # fmt: skip
    load = "o = load(in{2}); f = fieldnames(o); otf = o.(f{1}); "
    return [
        # the live script's values (sim3D's defaults), the OTF from the PSF
        Case("realdata.frame5", code="simReconFrame(in{1}, in{2}, in{3:end}); out = {};",
             args=[InPath("data"), InPath("psf"), "useGPU", False, "DS", True], nargout=0,
             python=py_real_frame, inputs=d5, tree=_RECON_TREE, marks=_MARKS),
        # testSimRecon.m's call, with the 2020 OTF
        Case("realdata.frame5_test_call",
             code=load + "simReconFrame(in{1}, otf, in{3:end}); out = {};",
             args=[InPath("data"), InPath("otf"), "useGPU", False, "perdecomp", True,
                   "edgeTaper", True, "DS", True], nargout=0, python=py_real_frame_mat,
             inputs=d5m, tree=_RECON_TREE, marks=_MARKS),
        # the 3-phase set with its live script's values
        Case("realdata.frame3", code="simReconFrame(in{1}, in{2}, in{3:end}); out = {};",
             args=[InPath("data"), InPath("psf"), "useGPU", False, "DS", True, "perdecomp", True,
                   *three],
             nargout=0, python=py_real_frame, inputs=d3, tree=_RECON_TREE, marks=_MARKS),
    ]  # fmt: skip


# ---------------------------------------------------------------------------------------------
# GPU: MATLAB's gpuArray path against CuPy's
# ---------------------------------------------------------------------------------------------


def py_gpu_otf(psf):
    return matlab.sim_PSFtoOTF_gen(psf, "useGPU", True, "gpuPrecision", "single")


def py_gpu_recon(psf, data):
    otf = matlab.sim_PSFtoOTF_gen(psf, "useGPU", True, "gpuPrecision", "single")
    return matlab.simRecon(data, otf, "useGPU", True)


def py_gpu_frame(d, name, *opts):
    matlab.simReconFrame(d + name, d + "psf.tif", "useGPU", True, *opts)
    return []


def _gpu_cases() -> list[Case]:
    gtree = tree(per_file={"*.tif": R6_GPU})
    return [
        Case("gpu.otf",
             code="out = {sim_PSFtoOTF_gen(in{1}, 'useGPU', true, 'gpuPrecision', 'single')};",
             args=[In("psf")], python=py_gpu_otf, inputs={"psf": Value(psf_m)}, device="gpu",
             compare=R4_OTF),
        Case("gpu.recon",
             code="otf = sim_PSFtoOTF_gen(in{1}, 'useGPU', true, 'gpuPrecision', 'single'); "
             "out = {gather(simRecon(gpuArray(in{2}), otf, 'useGPU', true))};",
             args=[In("psf"), In("data")], python=py_gpu_recon,
             inputs={"psf": Value(psf_m), "data": Value(data_m)}, device="gpu", compare=R6_GPU),
        Case("gpu.frame",
             code="simReconFrame([in{1}, in{2}], [in{1}, 'psf.tif'], 'useGPU', true, in{3:end}); "
             "out = {};",
             args=[InPath("d"), "data.tif", "DS", True], nargout=0, python=py_gpu_frame,
             inputs={"d": Tree(frame_tree(), "d")}, device="gpu", tree=gtree),
        Case("gpu.realdata.frame5_test_call",
             code="o = load(in{2}); f = fieldnames(o); otf = o.(f{1}); "
             "simReconFrame(in{1}, otf, in{3:end}); out = {};",
             args=[InPath("data"), InPath("otf"), "useGPU", True, "perdecomp", True,
                   "edgeTaper", True, "DS", True], nargout=0, python=py_real_frame_mat,
             inputs={"data": Data(_DEMO + "Cell_5phase_small.tif", "Cell_5phase_small.tif"),
                     "otf": Data(_DEMO + "PSF_5phas_OTF_normalized.mat", "otf.mat")},
             device="gpu", tree=gtree, marks=_MARKS),
    ]  # fmt: skip


CASES = _recon_cases() + _frame_cases() + _wrapper_cases() + _realdata_cases() + _gpu_cases()


@oracle.parametrize(CASES)
def test_matlab(case, tmp_path):
    oracle.check(case, tmp_path)


# ---------------------------------------------------------------------------------------------
# the port's own tests: physics on the synthetic data, the wrappers in local mode
# ---------------------------------------------------------------------------------------------


def _otf():
    from petakit5d.sim.otf import sim_psf_to_otf

    return sim_psf_to_otf(synthetic.phase_psf(PSF_SHAPE), use_gpu=False, gpu_precision="single")


def test_reconstruction_doubles_the_lateral_size_and_extends_the_spectrum():
    from petakit5d.sim.recon import sim_recon_volume

    raw = synthetic.phase_stack(SHAPE, BEADS)
    r = sim_recon_volume(raw, _otf(), use_gpu=False, perdecomp=False, edge_taper=False)
    assert r.shape == (SHAPE[0], 2 * SHAPE[1], 2 * SHAPE[2]) and r.dtype == np.float32
    # the brightest bead (z 4, y 17.3, x 21.6) is the brightest spot of its plane, at twice its
    # lateral position
    iy, ix = np.unravel_index(int(np.argmax(r[4])), r[4].shape)
    assert abs(iy - 2 * 17.3) <= 3 and abs(ix - 2 * 21.6) <= 3


def test_shift_vectors_start_at_the_lattice_and_refine_a_little(monkeypatch):
    """the guessed shift vectors are the lattice's frequency (orders -2, -1 along y), the masked
    NCC refines them by a fraction of their length, and the positive orders mirror them"""
    from petakit5d.sim import recon as R

    seen = {}
    real = R._assemble

    def spy(ops, dk_sep, o_scaled, b_pls, p_vec, shape, dk_data, k):
        seen["p"] = p_vec.copy()
        seen["dk"] = np.asarray(dk_data, dtype=np.float64)
        return real(ops, dk_sep, o_scaled, b_pls, p_vec, shape, dk_data, k)

    monkeypatch.setattr(R, "_assemble", spy)
    raw = synthetic.phase_stack(SHAPE, BEADS)
    R.sim_recon_volume(raw, _otf(), use_gpu=False, perdecomp=False, edge_taper=False)
    p, dk = seen["p"][:, :, 0], seen["dk"]
    for row, order in ((0, -2), (1, -1)):
        guess = order / 1.2021 / dk[0]
        assert abs(p[row, 0] - guess) < 0.2 * abs(guess) and abs(p[row, 1]) < 1.5
    assert np.array_equal(p[2], np.zeros(3))
    assert np.array_equal(p[3:], -p[1::-1])


def test_sim_recon_file_writes_the_result_and_its_mip(tmp_path):
    d = str(tmp_path) + "/"
    frame_tree()(tmp_path)
    from petakit5d.sim.file import sim_recon_file

    vol = sim_recon_file(d + "data.tif", d + "psf.tif", use_gpu=False)
    from petakit5d.io import read_tiff

    out = read_tiff(d + "sim_recon/data_recon.tif")
    mip = read_tiff(d + "sim_recon/MIPs/data_MIP_z.tif")
    assert out.shape == (SHAPE[0], 2 * SHAPE[1], 2 * SHAPE[2]) and out.dtype == np.float32
    assert np.all(out >= 0)
    assert np.array_equal(mip, vol.max(axis=0))


def test_sim_recon_dataset_runs_its_tasks_locally(tmp_path):
    from petakit5d.io import read_tiff
    from petakit5d.sim.dataset import sim_recon_dataset

    frame_tree()(tmp_path)
    os.rename(tmp_path / "data.tif", tmp_path / "cell_CamA.tif")
    done = sim_recon_dataset(str(tmp_path), [str(tmp_path / "psf.tif")], channel_patterns=["CamA"],
                             parse_cluster=False, use_gpu=False)  # fmt: skip
    assert done == [True]
    assert read_tiff(str(tmp_path / "sim_recon" / "cell_CamA_recon.tif")).shape[1:] == (72, 64)


def test_deskew_phases_dataset_and_rotate_dataset_run_locally(tmp_path):
    from petakit5d.sim.dataset import deskew_phases_dataset

    frame_tree(psf=False)(tmp_path)
    os.rename(tmp_path / "data.tif", tmp_path / "cell_CamA.tif")
    assert deskew_phases_dataset(str(tmp_path), 0.108, 0.3, channel_patterns=["CamA"],
                                 parse_cluster=False) == [True]  # fmt: skip
    assert (tmp_path / "DS" / "cell_CamA.tif").exists()


def test_automatic_processing_deskews_then_reconstructs(tmp_path, monkeypatch, capsys):
    from petakit5d.sim import automatic

    monkeypatch.setattr(automatic, "_PAUSE", 0.05)
    frame_tree()(tmp_path)
    os.rename(tmp_path / "data.tif", tmp_path / "cell_CamA.tif")
    automatic.sim_recon_automatic_processing(
        str(tmp_path), psfs=[str(tmp_path / "psf.tif")], channel_patterns=["CamA"],
        parse_cluster=False, use_gpu=False, par_pool_size=2, xy_pixel_size=0.108, dz=0.3,
    )  # fmt: skip
    assert (tmp_path / "DS" / "cell_CamA.tif").exists()
    assert (tmp_path / "DS" / "sim_recon" / "cell_CamA_recon.tif").exists()
    out = capsys.readouterr().out
    assert "Finished Deskew on 1 file(s)" in out and "Finished Recon on 1 file(s)" in out


def _streamed(tmp_path, monkeypatch, stage):
    """a streaming run of one stage on two files, its tasks replaced (they only make their
    results): the names each job got, and a list of what to do at each pause: call it, or let
    that many minutes pass"""
    from petakit5d.jobs import framework
    from petakit5d.sim import automatic

    given, at_pause = [], []
    real, now = time.time, [0.0]
    monkeypatch.setattr(time, "time", lambda: real() + now[0])

    def run_tasks(inputs, outputs, tasks, **kw):
        given.append([os.path.basename(p) for p in inputs])
        for p in outputs:
            Path(p).write_bytes(b"")  # (deskew's have the raw files' names; no os.open here)
        return [True] * len(outputs)

    def sleep(_t):
        do = at_pause.pop(0) if at_pause else 0
        if callable(do):
            do()
        else:
            now[0] += 60 * do

    monkeypatch.setattr(framework, "run_tasks", run_tasks)
    monkeypatch.setattr(automatic, "time", SimpleNamespace(time=time.time, sleep=sleep))
    names = ["a_CamA.tif", "b_CamA.tif"]
    for n in names:
        (tmp_path / n).write_bytes(b"x")
    (tmp_path / "psf.tif").write_bytes(b"x")

    def go(unit_wait_time=2, max_modify_time=5):
        automatic.sim_recon_automatic_processing(
            str(tmp_path), psfs=[str(tmp_path / "psf.tif")], channel_patterns=["CamA"],
            parse_cluster=False, use_gpu=False, par_pool_size=1, xy_pixel_size=0.108, dz=0.3,
            deskew=stage == "deskew", recon=stage == "recon", streaming=True,
            unit_wait_time=unit_wait_time, max_modify_time=max_modify_time,
        )  # fmt: skip

    return names, given, at_pause, go


@pytest.mark.parametrize("stage", ["deskew", "recon"])
def test_streaming_counts_a_new_file_with_an_old_time_from_when_it_came(
    tmp_path, monkeypatch, stage
):
    """(parity row PL2) a file that comes during the run and is dated an hour back (a copy with
    its old time, a file server whose clock is behind) is left until it has stayed the same for
    unit_wait_time"""
    names, given, at_pause, go = _streamed(tmp_path, monkeypatch, stage)
    new, seen = tmp_path / names[1], []
    new.unlink()
    _minutes_ago(tmp_path / names[0], 60)

    def write(n):
        new.write_bytes(bytes(n))
        _minutes_ago(new, 60)
        seen.append(list(given))

    at_pause += [lambda: write(1), 1.5, lambda: write(2), 1.5, lambda: seen.append(list(given)), 1]
    at_pause += [70]  # (max_modify_time after that the run ends)
    go(max_modify_time=65)
    assert seen == [[names[:1]]] * 3 and given == [names[:1], names[1:]]


def _minutes_ago(path, minutes):
    t = time.time() - 60 * minutes
    os.utime(path, (t, t))


@pytest.mark.parametrize("stage", ["deskew", "recon"])
def test_streaming_names_a_file_that_is_held_back_for_long(tmp_path, monkeypatch, stage):
    """(parity row PL2) 10 times unit_wait_time (2 minutes), once"""
    names, given, at_pause, go = _streamed(tmp_path, monkeypatch, stage)
    for n in names:
        _minutes_ago(tmp_path / n, 60)
    os.utime(tmp_path / names[1])
    for _ in range(40):
        at_pause += [1, lambda: os.utime(tmp_path / names[1], (time.time(),) * 2)]
    at_pause += [30]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        go()
    said = [str(x.message) for x in w if "held back" in str(x.message)]
    assert len(said) == 1 and names[1] in said[0] and names[0] not in said[0]
    assert given == [names[:1], names[1:]]


@pytest.mark.parametrize("stage", ["deskew", "recon"])
def test_streaming_leaves_a_file_still_written_though_stat_shows_it_old(
    tmp_path, monkeypatch, stat_shows, stage
):
    """(parity row PL2) another machine writes a file and this one's stat still gives its earlier
    time: it is left for a later round, and the run goes on until it was taken"""
    names, given, at_pause, go = _streamed(tmp_path, monkeypatch, stage)
    for n in names:
        _minutes_ago(tmp_path / n, 10)
    os.utime(tmp_path / names[1])
    stat_shows(tmp_path / names[1], time.time() - 600)
    at_pause += [0, 3]
    go()
    assert given == [names[:1], names[1:]]


@pytest.mark.parametrize("stage", ["deskew", "recon"])
def test_streaming_takes_no_file_too_young_and_ends_with_every_file(tmp_path, monkeypatch, stage):
    """(parity row PL2) neither file is unit_wait_time old, the older one too (MATLAB's deskew,
    and the port's before, took it); the run goes on until both are, past max_modify_time"""
    names, given, at_pause, go = _streamed(tmp_path, monkeypatch, stage)
    for n, m in zip(names, (1.5, 0), strict=True):
        _minutes_ago(tmp_path / n, m)
    seen = []
    at_pause += [lambda: seen.append(list(given)), 0.6, lambda: seen.append(list(given)), 1.5]
    go(max_modify_time=0)
    assert seen == [[], [names[:1]]] and given == [names[:1], names[1:]]


@pytest.mark.parametrize("stage", ["deskew", "recon"])
def test_streaming_without_a_wait_takes_files_at_once(tmp_path, monkeypatch, stage):
    names, given, at_pause, go = _streamed(tmp_path, monkeypatch, stage)
    go(unit_wait_time=0, max_modify_time=0)
    assert given == [names]


@pytest.mark.parametrize("streaming", [True, False])
def test_a_deskew_that_ends_just_after_a_round_s_look_is_reconstructed(
    tmp_path, monkeypatch, streaming
):
    """the deskew's results come after the round looked for them and before it asks whether the
    job is done: one more round reconstructs them (MATLAB, and the port before, ended there,
    without a word)"""
    import concurrent.futures

    from petakit5d.sim import automatic

    class Job(concurrent.futures.Future):
        def done(self):
            if not super().done():
                self.set_result(self.work())
            return True

    class Pool:
        def __init__(self, max_workers):
            pass

        def submit(self, fn, *a, **kw):
            job = Job()
            job.work = lambda: fn(*a, **kw)
            return job

        def shutdown(self, wait):
            pass

    names, given, _, _ = _streamed(tmp_path, monkeypatch, "both")
    monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", Pool)
    automatic.sim_recon_automatic_processing(
        str(tmp_path), psfs=[str(tmp_path / "psf.tif")], channel_patterns=["CamA"],
        parse_cluster=False, use_gpu=False, xy_pixel_size=0.108, dz=0.3, streaming=streaming,
        unit_wait_time=0, max_modify_time=0,
    )  # fmt: skip
    assert given == [names, names]  # (deskewed, then reconstructed)
    for n in names:
        assert (tmp_path / "DS" / "sim_recon" / n.replace(".tif", "_recon.tif")).exists()


def test_streaming_goes_on_when_a_file_goes_away_during_a_look(tmp_path, monkeypatch):
    """a file too young to be taken is removed between a round's listing and the look at its
    time: the run ended there with FileNotFoundError"""
    from petakit5d.core import paths

    names, given, at_pause, go = _streamed(tmp_path, monkeypatch, "deskew")
    listed, listing = [], paths.matlab_dir

    def look(p):
        entries = listing(p)
        listed.append(p)
        if len(listed) == 2:  # (the first round's second listing, for the files' ages)
            os.remove(tmp_path / names[1])
        return entries

    monkeypatch.setattr(paths, "matlab_dir", look)
    at_pause.append(3)
    go(max_modify_time=0)
    assert given == [names[:1]] and len(listed) > 2


def test_streaming_without_an_end_is_refused(tmp_path, monkeypatch):
    """with unit_wait_time=inf no file is ever old enough, and the run waits for the young ones"""
    from petakit5d.sim.recon import SimError

    names, given, at_pause, go = _streamed(tmp_path, monkeypatch, "deskew")
    at_pause.extend([0] * 3 + [lambda: pytest.fail("The run goes on.")])
    with pytest.raises(SimError, match="unit_wait_time is inf"):
        go(unit_wait_time=float("inf"), max_modify_time=0)
    assert given == []


@pytest.mark.parametrize("stage", ["deskew", "recon"])
def test_streaming_opens_old_files_once(tmp_path, monkeypatch, opened, stage):
    names, given, at_pause, go = _streamed(tmp_path, monkeypatch, stage)
    for n in names:
        _minutes_ago(tmp_path / n, 4)
    # (4 minutes old: two more rounds, until they are older than max_modify_time)
    at_pause += [0, 2]
    go()
    assert given == [names] and at_pause == []
    assert sorted(x for x in opened if x in names) == names


@pytest.mark.skipif(not hasattr(os, "umask") or os.name != "posix", reason="POSIX modes")
def test_automatic_processing_makes_its_folders_group_writable(tmp_path, monkeypatch):
    """simReconAutomaticProcessing's mkdir + fileattrib '+w','g' of the DS/DSR folder and of the
    results folder, under a umask that leaves group write out (a job's default 022)"""
    import stat

    from petakit5d.sim import automatic

    monkeypatch.setattr(automatic, "_PAUSE", 0.05)
    frame_tree()(tmp_path)
    os.rename(tmp_path / "data.tif", tmp_path / "cell_CamA.tif")
    old = os.umask(0o022)
    try:
        automatic.sim_recon_automatic_processing(
            str(tmp_path), psfs=[str(tmp_path / "psf.tif")], channel_patterns=["CamA"],
            parse_cluster=False, use_gpu=False, par_pool_size=2, xy_pixel_size=0.108, dz=0.3,
        )  # fmt: skip
    finally:
        os.umask(old)
    for fol in (tmp_path / "DS", tmp_path / "DS" / "sim_recon"):
        assert fol.is_dir() and os.stat(fol).st_mode & stat.S_IWGRP, fol


@pytest.mark.gpu
def test_gpu_path_runs_on_the_gpu_and_agrees_with_the_cpu(monkeypatch):
    from petakit5d.sim import recon as R

    raw = synthetic.phase_stack(SHAPE, BEADS)
    otf = _otf()
    paths = []
    real = R._Ops.__init__

    def spy(self, gpu, *a):
        paths.append(gpu)
        real(self, gpu, *a)

    monkeypatch.setattr(R._Ops, "__init__", spy)
    g = R.sim_recon_volume(raw, otf, use_gpu=True, perdecomp=True, edge_taper=True)
    c = R.sim_recon_volume(raw, otf, use_gpu=False, perdecomp=True, edge_taper=True)
    assert paths == [True, False]
    assert isinstance(g, np.ndarray) and g.dtype == np.float32 and g.shape == c.shape
    assert np.linalg.norm(g - c) / np.linalg.norm(c) < 1e-3


# ---------------------------------------------------------------------------------------------
# no silent wrong or partial results (Y05)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "names"),
    [
        ({"na_det": 1.1, "save_16bit": True}, ["na_det", "save_16bit"]),
        ({"pxl_dim_data": (0.2, 0.108, 0.108)}, ["pxl_dim_data"]),
        ({"w": 1e-3, "overwrite": True, "uuid": "x"}, ["w", "overwrite"]),
        ({"pxl_dim_psf": (0.10716535899579933, 0.11)}, ["pxl_dim_psf"]),
    ],
)
def test_sim_recon_dataset_refuses_what_it_does_not_pass_on(tmp_path, given, names):
    """the optics, voxel sizes, overwrite, save_16bit and the rest are not passed to the tasks
    (MATLAB's wrapper would reconstruct every file with the defaults): refused, nothing run"""
    from petakit5d.sim.dataset import sim_recon_dataset

    frame_tree()(tmp_path)
    os.rename(tmp_path / "data.tif", tmp_path / "cell_CamA.tif")
    with pytest.raises(SimError, match=", ".join(names)) as err:
        sim_recon_dataset(str(tmp_path), [str(tmp_path / "psf.tif")], channel_patterns=["CamA"],
                          parse_cluster=False, use_gpu=False, **given)  # fmt: skip
    assert err.value.identifier == "petakit5d:sim:parameterNotPassed"
    assert not (tmp_path / "sim_recon").exists()


def test_sim_recon_dataset_takes_the_defaults_given(tmp_path):
    """the defaults given explicitly (a list for a tuple, [] for None) are not refused"""
    from petakit5d.sim.dataset import sim_recon_dataset

    assert sim_recon_dataset(str(tmp_path), [str(tmp_path / "psf.tif")], channel_patterns=["CamA"],
                             parse_cluster=False, use_gpu=False, na_det=1.0, overwrite=False,
                             pxl_dim_data=[0.16074803849369898, 0.11, 0.11], crop=[],
                             erode_maskfile="") == []  # fmt: skip


def test_the_sim_wrappers_take_job_settings(tmp_path):
    """job settings a wrapper does not pass on change no file: accepted; cpus_per_task,
    slurm_param and the dataset wrappers' job_log_dir, which they do not pass to the framework,
    with a warning"""
    import warnings

    from petakit5d.sim import automatic
    from petakit5d.sim.dataset import deskew_phases_dataset, rotate_3d_dataset, sim_recon_dataset
    from petakit5d.sim.recon import SimWarning

    d = str(tmp_path)
    jobs = {"uuid": "x", "max_trial_num": 5, "unit_wait_time": 1, "master_cpu": True,
            "cpu_max_mem": 100, "large_file": True}  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("error", SimWarning)
        assert sim_recon_dataset(d, [d + "/psf.tif"], parse_cluster=False, use_gpu=False,
                                 split_jobs_by_channel_pattern=True, **jobs) == []  # fmt: skip
        assert deskew_phases_dataset(d, 0.108, 0.3, parse_cluster=False, chunk_size=(9, 9, 9),
                                     overlap=3, max_sub_volume=1e6, **jobs) == []  # fmt: skip
        assert rotate_3d_dataset(d, 0.108, 0.3, parse_cluster=False, max_sub_volume=1e6,
                                 **jobs) == []  # fmt: skip
    for call in (
        lambda: sim_recon_dataset(d, [d + "/psf.tif"], parse_cluster=False, cpus_per_task=24),
        lambda: deskew_phases_dataset(d, 0.108, 0.3, parse_cluster=False, job_log_dir=d),
        lambda: automatic.sim_recon_automatic_processing(
            d, parse_cluster=False, use_gpu=False, slurm_param="-p other"
        ),
    ):
        with pytest.warns(SimWarning) as rec:
            call()
        assert [w.message.identifier for w in rec if isinstance(w.message, SimWarning)].count(
            "petakit5d:sim:parameterNotUsed"
        ) == 1


def test_the_matlab_names_of_the_sim_wrappers_refuse_too(tmp_path):
    """through the MATLAB-name layer: refused off the defaults, taken at them (an empty folder:
    nothing to run)"""
    d, psf = str(tmp_path), [str(tmp_path / "psf.tif")]
    for call, off in (
        (lambda *o: matlab.simRecon_data_wrapper(d, psf, "parseCluster", False, *o),
         ("NA_det", 1.1)),
        (lambda *o: matlab.deskewPhases_data_wrapper(d, 0.108, 0.3, "parseCluster", False, *o),
         ("Save16bit", True)),
        (lambda *o: matlab.Rotate3D_data_wrapper(d, 0.108, 0.3, "parseCluster", False, *o),
         ("Overwrite", True)),
        (lambda *o: matlab.simReconAutomaticProcessing(d, "parseCluster", False, "useGPU", False,
                                                       *o),
         ("Overwrite", True)),
    ):  # fmt: skip
        call()
        with pytest.raises(SimError) as err:
            call(*off)
        assert err.value.identifier == "petakit5d:sim:parameterNotPassed"


def _python_pool_in_forked_child() -> None:
    from petakit5d.sim import recon as R

    out = np.zeros(64)

    def fn(lo, hi):
        out[lo:hi] = 1

    R._par(64, fn, 4)
    os._exit(0 if out.all() else 3)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork on this platform")
def test_the_python_thread_pools_work_in_a_forked_child():
    """the Python thread pools of the reconstruction (``recon._par``) only: a child forked
    after the parent's pools started their threads gets new pools (the kept executors have no
    threads in the child: their work never ran, the child hung). The C++ kernels' OpenMP pools
    in a forked child are not covered here: the package-wide fork handling covers them."""
    import multiprocessing
    import threading
    import warnings

    from petakit5d.sim import recon as R

    barrier = threading.Barrier(4)
    R._par(4, lambda lo, hi: barrier.wait(30), 4)  # (all 4 threads must start to pass)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)  # (fork of a threaded process)
        p = multiprocessing.get_context("fork").Process(target=_python_pool_in_forked_child)
        p.start()
    p.join(60)
    if p.is_alive():
        p.kill()
        p.join()
        pytest.fail("the forked child hung in the SIM Python thread pool")
    assert p.exitcode == 0


def _chunks_fail(monkeypatch):
    from petakit5d.sim import recon as R

    def boom(*a, **k):
        raise R.SimError("no memory left")

    monkeypatch.setattr(R, "sim_recon_volume", boom)


def _ids(rec, ident):
    return [w for w in rec if getattr(w.message, "identifier", "") == ident]


def test_failed_chunks_are_reported(tmp_path, monkeypatch):
    """MATLAB leaves a chunk whose reconstruction fails 0 and publishes the file: kept, with a
    warning that counts them and gives the first error, and a file beside the result naming
    them, which a later complete result removes; pk5d ends with 1 then (parity row TL1)"""
    from petakit5d.cli.main import main
    from petakit5d.io import read_tiff
    from petakit5d.sim.file import failed_chunks_file, sim_recon_file
    from petakit5d.sim.recon import SimWarning

    _chunks_fail(monkeypatch)
    frame_tree()(tmp_path)
    d = str(tmp_path) + "/"
    with pytest.warns(SimWarning) as rec:
        sim_recon_file(d + "data.tif", d + "psf.tif", use_gpu=False)
    (w,) = [x.message for x in _ids(rec, "petakit5d:sim:chunksFailed")]
    assert "1 of 1 chunks failed" in str(w) and "no memory left" in str(w)
    result = d + "sim_recon/data_recon.tif"
    assert not read_tiff(result).any()
    with open(failed_chunks_file(result)) as f:
        assert "chunk 1: SimError: no memory left" in f.read()
    argv = ["sim_recon_file", d + "data.tif", d + "psf.tif", "--use-gpu=false"]
    os.remove(result)
    assert main(argv) == 1
    monkeypatch.undo()
    os.remove(result)
    assert main(argv) == 0
    assert read_tiff(result).any() and not os.path.exists(failed_chunks_file(result))


@pytest.mark.parametrize("wrapper", ["dataset", "automatic"])
def test_failed_chunks_reach_the_caller_of_a_stage(tmp_path, monkeypatch, capsys, wrapper):
    """the tasks' failed chunks (as a cluster job would leave them: the file beside the
    result): the dataset wrapper and the automatic stage warn the caller, each time, and count
    for the exit status of pk5d (parity row TL1)"""
    import warnings

    from petakit5d.pipeline import datasets
    from petakit5d.sim import automatic
    from petakit5d.sim.dataset import sim_recon_dataset

    _chunks_fail(monkeypatch)
    monkeypatch.setattr(automatic, "_PAUSE", 0.05)
    frame_tree()(tmp_path)
    os.rename(tmp_path / "data.tif", tmp_path / "cell_CamA.tif")
    d = str(tmp_path)
    if wrapper == "dataset":

        def call(**kw):
            sim_recon_dataset(d, [d + "/psf.tif"], channel_patterns=["CamA"],
                              parse_cluster=False, use_gpu=False, **kw)  # fmt: skip

    else:

        def call(**kw):
            automatic.sim_recon_automatic_processing(
                d, psfs=[d + "/psf.tif"], channel_patterns=["CamA"], parse_cluster=False,
                use_gpu=False, par_pool_size=2, deskew=False, **kw,
            )  # fmt: skip

    before = datasets.failed_calls()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("default")
        call()
        call()  # (results exist: skipped, the failed chunks still reported)
    assert datasets.failed_calls() == before + 2
    stage = [w for w in _ids(rec, "petakit5d:sim:chunksFailed") if "cell_CamA_recon.tif" in str(
        w.message) and "results" in str(w.message)]  # fmt: skip
    assert len(stage) == 2
    if wrapper == "automatic":
        assert "Finished Recon on 1 file(s)" in capsys.readouterr().out


def test_the_rotate_hint_names_only_what_rotate_file_takes(tmp_path):
    from petakit5d.sim.dataset import rotate_3d_dataset

    with pytest.raises(SimError) as err:
        rotate_3d_dataset(str(tmp_path), 0.108, 0.3, parse_cluster=False,
                          s_cmos_camera_flip=True)  # fmt: skip
    assert "rotate_file" not in str(err.value)
    with pytest.raises(SimError, match="rotate_file takes overwrite"):
        rotate_3d_dataset(str(tmp_path), 0.108, 0.3, parse_cluster=False, overwrite=True)


@pytest.mark.parametrize("how", ["flags", "raises", "no_output"])
def test_a_failed_stage_of_the_automatic_processing_is_reported(tmp_path, monkeypatch, capsys,
                                                                how):  # fmt: skip
    """a stage whose tasks have no result (the framework's done flags false, as a cluster job
    that failed gives them; its call raised; or a done flag without its output, as for a task
    whose input went away): "Failed ..." and a warning each time, not "Finished ..." (MATLAB
    reports every stage finished: its futures are not read)"""
    import warnings

    from petakit5d.jobs import framework
    from petakit5d.sim import automatic

    def failed(inputs, outputs, tasks, **kw):
        if how == "raises":
            raise RuntimeError("no GPU")
        return [how == "no_output"] * len(outputs)

    monkeypatch.setattr(automatic, "_PAUSE", 0.05)
    monkeypatch.setattr(framework, "run_tasks", failed)
    frame_tree()(tmp_path)
    os.rename(tmp_path / "data.tif", tmp_path / "cell_CamA.tif")
    want = "RuntimeError: no GPU" if how == "raises" else "1 of 1 tasks have no result"
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("default")
        for _ in range(2):  # (the same text twice: shown twice)
            automatic.sim_recon_automatic_processing(
                str(tmp_path), psfs=[str(tmp_path / "psf.tif")], channel_patterns=["CamA"],
                parse_cluster=False, use_gpu=False, par_pool_size=2, deskew=False,
            )  # fmt: skip
    got = _ids(rec, "petakit5d:sim:stageFailed")
    assert len(got) == 2 and all(re.search(f"Recon on 1 file.*{want}", str(w.message)) for w in got)
    out = capsys.readouterr().out
    assert "Finished" not in out and out.count("Failed Recon on 1 file(s)") == 2


@pytest.mark.parametrize(
    ("dtype", "background", "expected"),
    [
        (np.int16, 105, [0, 5, 0]),
        (np.int16, 104.5, [0, 6, 0]),
        (np.int32, 105, [0, 5, 0]),
        (np.uint16, 105, [0, 5, 0]),
        (np.float32, 105, [0, 5, 0]),
    ],
)
def test_background_subtraction_sets_negative_values_to_0(dtype, background, expected):
    """``data = data - Background; data(data < 0) = 0`` in the data's class: signed integers
    too (they kept their negative values)"""
    from petakit5d.sim.recon import _subtract_background

    d = _subtract_background(np.array([100, 110, 90], dtype=dtype), background)
    assert d.dtype == np.dtype(dtype) and d.tolist() == expected


def test_an_odd_size_in_one_chunk_is_matlabs_index_error(tmp_path):
    """the chunk widened to an even size ends past the image: MATLAB's index error, nothing
    written (a NumPy slice clipped it: an odd chunk, the result's last row left 0)"""
    from petakit5d.sim.file import sim_recon_file

    frame_tree(data=lambda: data_m(shape=(10, 35, 32)))(tmp_path)
    d = str(tmp_path) + "/"
    with pytest.raises(SimError, match="Index in position 1 exceeds array bounds") as err:
        sim_recon_file(d + "data.tif", d + "psf.tif", use_gpu=False)
    assert err.value.identifier == "MATLAB:badsubscript"
    assert not os.path.exists(d + "sim_recon/data_recon.tif")


def test_the_deskewed_phases_are_written_under_another_name_first(tmp_path, monkeypatch):
    """the DS file marks the deskew task done and is the reconstruction's input: a write that
    fails leaves neither it nor its temporary file (which the stages' listings do not match)"""
    import petakit5d.io as pio
    from petakit5d.sim.file import deskew_phases_file

    frame_tree(psf=False)(tmp_path)
    real = pio.write_tiff
    names = []

    def killed(img, path, **kw):
        names.append(os.path.basename(path))
        real(img, path, **kw)
        raise OSError("no space left on the device")

    monkeypatch.setattr(pio, "write_tiff", killed)
    with pytest.raises(OSError, match="no space left"):
        deskew_phases_file(str(tmp_path / "data.tif"), 0.108, 0.3)
    assert names and not names[0].endswith(".tif")
    assert os.listdir(tmp_path / "DS") == []
    monkeypatch.setattr(pio, "write_tiff", real)
    deskew_phases_file(str(tmp_path / "data.tif"), 0.108, 0.3)
    assert os.listdir(tmp_path / "DS") == ["data.tif"]


def test_the_deskewed_phases_keep_a_result_another_writer_published(tmp_path, monkeypatch):
    """a result that appears while the deskew runs (another writer's) is kept (jobs.publish's
    rule); one that was there before the call is rewritten (a direct call, as MATLAB's)"""
    import petakit5d.io as pio
    from petakit5d.io import read_tiff
    from petakit5d.sim.file import deskew_phases_file

    frame_tree(psf=False)(tmp_path)
    final = tmp_path / "DS" / "data.tif"
    real = pio.write_tiff

    def other_writer_first(img, path, **kw):
        real(img, path, **kw)
        real(np.ones((2, 3, 4), np.float32), str(final))

    monkeypatch.setattr(pio, "write_tiff", other_writer_first)
    deskew_phases_file(str(tmp_path / "data.tif"), 0.108, 0.3)
    assert read_tiff(str(final)).shape == (2, 3, 4)
    assert os.listdir(tmp_path / "DS") == ["data.tif"]
    monkeypatch.setattr(pio, "write_tiff", real)
    deskew_phases_file(str(tmp_path / "data.tif"), 0.108, 0.3)
    assert read_tiff(str(final)).shape != (2, 3, 4)


def test_overwrite_replaces_the_result_and_its_failed_chunks_file(tmp_path, monkeypatch):
    """with overwrite an existing result is replaced (MATLAB's movefile), and the failed chunks
    file follows the result published: a run whose chunks fail over a complete result, then a
    complete run over that"""
    from petakit5d.io import read_tiff
    from petakit5d.sim.file import failed_chunks_file, sim_recon_file

    frame_tree()(tmp_path)
    d = str(tmp_path) + "/"
    result = d + "sim_recon/data_recon.tif"
    sim_recon_file(d + "data.tif", d + "psf.tif", use_gpu=False)
    assert read_tiff(result).any() and not os.path.exists(failed_chunks_file(result))
    _chunks_fail(monkeypatch)
    with pytest.warns(Warning):
        sim_recon_file(d + "data.tif", d + "psf.tif", use_gpu=False, overwrite=True)
    assert not read_tiff(result).any() and os.path.exists(failed_chunks_file(result))
    monkeypatch.undo()
    sim_recon_file(d + "data.tif", d + "psf.tif", use_gpu=False, overwrite=True)
    assert read_tiff(result).any() and not os.path.exists(failed_chunks_file(result))


def test_a_failed_replace_keeps_the_failed_chunks_file(tmp_path, monkeypatch):
    """a zeros result with its failed chunks file, then an overwrite whose replace fails (a
    viewer holds the file on Windows): the zeros result keeps its file"""
    from petakit5d.io import read_tiff
    from petakit5d.sim.file import failed_chunks_file, sim_recon_file

    frame_tree()(tmp_path)
    d = str(tmp_path) + "/"
    result = d + "sim_recon/data_recon.tif"
    _chunks_fail(monkeypatch)
    with pytest.warns(Warning):
        sim_recon_file(d + "data.tif", d + "psf.tif", use_gpu=False)
    monkeypatch.undo()
    real = os.replace

    def held(src, dst):
        if os.path.normpath(os.fspath(dst)) == os.path.normpath(result):
            raise PermissionError("the file is open in another program")
        return real(src, dst)

    monkeypatch.setattr(os, "replace", held)
    with pytest.raises(PermissionError):
        sim_recon_file(d + "data.tif", d + "psf.tif", use_gpu=False, overwrite=True)
    monkeypatch.undo()
    assert not read_tiff(result).any() and os.path.exists(failed_chunks_file(result))


# ---------------------------------------------------------------------------------------------
# a named mask that is not there (R11)
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def clock(monkeypatch):
    """the waits for a file on a clock that only their pauses move (s), and what to do at a time"""
    from petakit5d.jobs import files as jfiles

    c = SimpleNamespace(now=0.0, at={})

    def pause(t):
        c.now += t
        for when in [w for w in c.at if w <= c.now]:
            c.at.pop(when)()

    monkeypatch.setattr(jfiles, "_pause", pause)
    monkeypatch.setattr(jfiles, "_clock", lambda: c.now)
    return c


def test_a_named_mask_that_is_gone_is_an_error(tmp_path, clock):
    """(parity row R11) as the deconvolution does: the file was eroded by its own edges instead,
    without a word"""
    from petakit5d.sim.file import sim_recon_file

    frame_tree()(tmp_path)
    d = f"{tmp_path}/"
    kw = {"use_gpu": False, "erode_maskfile": d + "mask_eroded.tif"}
    with pytest.raises(SimError, match="mask_eroded.tif") as err:
        sim_recon_file(d + "data.tif", d + "psf.tif", edge_erosion=2, **kw)
    assert err.value.identifier == "petakit5d:sim:maskGone" and "data.tif" in str(err.value)
    assert clock.now >= 120 and not os.path.exists(d + "sim_recon/data_recon.tif")
    # without erosion the mask changes nothing: no wait, as before; nor for a file that is done
    clock.now = 0.0
    sim_recon_file(d + "data.tif", d + "psf.tif", edge_erosion=0, **kw)
    assert os.path.exists(d + "sim_recon/data_recon.tif")
    sim_recon_file(d + "data.tif", d + "psf.tif", edge_erosion=2, **kw)
    assert clock.now == 0


def test_a_named_mask_that_comes_late_is_waited_for(tmp_path, clock):
    from petakit5d.io import read_tiff
    from petakit5d.sim.file import sim_recon_file

    got = {}
    for name, erosion in (("late", 2), ("there", 2), ("none", 0)):
        folder = tmp_path / name
        folder.mkdir()
        frame_tree()(folder)
        mask = folder / "mask_eroded.tif"
        make = lambda m=mask: write_tif(m, np.ones((4, 4, 2), np.uint8, order="F"))  # noqa: E731
        if name == "late":
            clock.at[clock.now + 30] = make
        elif name == "there":
            make()
        sim_recon_file(f"{folder}/data.tif", f"{folder}/psf.tif", use_gpu=False,
                       edge_erosion=erosion, erode_maskfile=str(mask))  # fmt: skip
        got[name] = read_tiff(f"{folder}/sim_recon/data_recon.tif")
    # (a mask that is there turns the file's own erosion off, as in MATLAB)
    np.testing.assert_array_equal(got["late"], got["none"])
    np.testing.assert_array_equal(got["there"], got["none"])


def test_a_file_that_makes_its_own_mask_waits_for_none(tmp_path, clock):
    """(parity row R11) with save_maskfile, as the deconvolution: also a named mask that is the one
    the file is about to make"""
    from petakit5d.io import read_tiff
    from petakit5d.sim.file import sim_recon_file

    frame_tree()(tmp_path)
    d, got = f"{tmp_path}/", []
    for mask in ("", d + "sim_recon/Masks/data_eroded.tif", d + "gone_eroded.tif"):
        sim_recon_file(d + "data.tif", d + "psf.tif", use_gpu=False, edge_erosion=2,
                       save_maskfile=True, erode_maskfile=mask)  # fmt: skip
        got.append(
            [read_tiff(d + f"sim_recon/{n}.tif") for n in ("data_recon", "Masks/data_eroded")]
        )
        shutil.rmtree(d + "sim_recon")
    assert clock.now == 0
    for some in got[1:]:
        for a, b in zip(some, got[0], strict=True):
            np.testing.assert_array_equal(a, b)


def test_the_automatic_run_waits_once_for_a_mask(tmp_path, clock, monkeypatch, capsys):
    """(parity row R11) not each file in its own job, which holds a GPU, again at each try"""
    from petakit5d.jobs import framework
    from petakit5d.sim import automatic

    monkeypatch.setattr(automatic, "_PAUSE", 0.05)
    monkeypatch.setattr(framework, "run_tasks", lambda *a, **k: pytest.fail("a job was sent"))
    frame_tree()(tmp_path)
    for name in ("a", "b", "c"):
        shutil.copy(tmp_path / "data.tif", tmp_path / f"{name}_CamA.tif")
    with pytest.warns(SimWarning, match="Recon on 3 file.*mask_eroded.tif is not there"):
        automatic.sim_recon_automatic_processing(
            str(tmp_path), psfs=[str(tmp_path / "psf.tif")], channel_patterns=["CamA"],
            deskew=False, parse_cluster=False, use_gpu=False, edge_erosion=2,
            erode_maskfile=str(tmp_path / "mask_eroded.tif"),
        )  # fmt: skip
    assert 120 <= clock.now < 240 and "Failed Recon on 3 file(s)" in capsys.readouterr().out
