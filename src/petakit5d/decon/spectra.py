"""The spectra of the deconvolution's FFTs on a GPU (``gpu_spectra``, Python-only; parity row
DC4).

``'half'``: the iterations run on half spectra (real-to-complex FFTs, the kernels of MATLAB's
decon_lucy_rfft_gpu_mex: ``kernels.decon_gpu.LucyRFFTGPU``), which hold everything the full
spectrum of real data does: half the FFT work and at most sizes 13 to 32% less GPU memory. The same
arithmetic up to its rounding, so the results differ in their last bits: of a real timepoint's two
channels (uint16) 2.0 and 4.5 voxels in a million, by one count (OMW, 2 iterations). The brighter
the data and the more iterations, the more (parity row DC4's table).

``'full'``: MATLAB's gpuArray loop on full complex spectra, MATLAB's default on the GPU (its bits).

None (the default everywhere but in the block task): ``'half'`` for the methods in
``HALF_BY_DEFAULT`` (OMW), ``'full'`` for the others. A dataset's function strings and an in-place
controller's block tasks name what runs; the block task itself takes None as ``'full'`` (what a
record without the option ran). ``decon_lucy`` and ``decon_lucy_omw`` don't take the option: their
``use_mex`` keeps MATLAB's default, the full spectra on a GPU.

With the methods 'original' and 'cudagen', which have no such FFTs, ``'half'`` is an error. It has
no effect on the CPU, whose decon runs on half spectra already (MATLAB's default there), nor
where the half-spectrum kernels don't take the data (double data, a background per voxel, debug
output): those run on full spectra.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from petakit5d.params import Param

__all__ = [
    "BLOCK_GPU_SPECTRA_PARAM",
    "GPU_SPECTRA_PARAM",
    "HALF_BY_DEFAULT",
    "MODES",
    "check_gpu_spectra",
    "half_on_gpu",
    "named",
    "resolve",
    "takes",
]

MODES = ("half", "full")
# THE DEFAULT (gpu_spectra None): 'half' for the methods listed here, 'full' (MATLAB's loop) for the
# others
HALF_BY_DEFAULT: tuple[str, ...] = ("omw",)
_BAD = "petakit5d:decon:gpuSpectra"

# the registry's declaration, the same in every decon function that takes it
GPU_SPECTRA_PARAM = Param(
    "gpuSpectra",
    None,
    "The spectra of the deconvolution's FFTs on a GPU ('omw' and 'simplified'): 'half' (real FFTs: "
    "half the FFT work, at most sizes 13 to 32% less GPU memory; the last bits differ, a few "
    "uint16 voxels in a million by 1 for usual data, more for very bright data or many iterations: "
    "parity row DC4) or 'full' (MATLAB's loop, its bits); None: the method's default, 'half' for "
    "OMW and 'full' for the others. No effect on the CPU, which runs on half spectra already.",
    python_only=True,
)
# the block task's: a record without the option is one of a run on full spectra
BLOCK_GPU_SPECTRA_PARAM = Param(
    "gpuSpectra",
    None,
    "The spectra of the deconvolution's FFTs on a GPU: 'half', or 'full' or None (MATLAB's loop) "
    "for every method; the in-place large-file decon names what it runs (parity row DC4).",
    python_only=True,
)


class GPUSpectraError(ValueError):
    def __init__(self, message: str):
        super().__init__(message)
        self.identifier = _BAD


def check_gpu_spectra(v: Any, method: str | None = None) -> str | None:
    """the mode in lower case: 'half' or 'full' (any case), or None (the method's default);
    else GPUSpectraError, also for 'half' with a ``method`` that has no such decon ('original',
    'cudagen')"""
    if v is None:
        return None
    if not (isinstance(v, str) and v.lower() in MODES):
        raise GPUSpectraError(f"gpu_spectra must be 'half', 'full' or None, not {v!r}")
    v = v.lower()
    if v == "half" and method is not None and str(method).lower() not in ("omw", "simplified"):
        raise GPUSpectraError(
            f"gpu_spectra 'half' is for the methods 'omw' and 'simplified', not {method!r}"
        )
    return v


def resolve(v: Any, method: str) -> str:
    """the mode a decon with ``method`` runs on a GPU: ``v``, or for None the default of
    ``HALF_BY_DEFAULT``"""
    v = check_gpu_spectra(v, method)
    if v is None:
        return "half" if str(method).lower() in HALF_BY_DEFAULT else "full"
    return v


def named(v: Any, method: str) -> str | None:
    """what a record of a GPU call (a dataset's function strings) names: ``v`` as given, or a
    default that isn't MATLAB's; None where None and MATLAB's 'full' are the same"""
    v = check_gpu_spectra(v, method)
    return "half" if v is None and resolve(None, method) == "half" else v


def takes(dtype: Any, background: Any, debug: bool) -> bool:
    """whether the half-spectrum kernels take a file: uint16 or single data (NumPy's or MATLAB's
    class name), a scalar background, no debug output"""
    single = str(dtype) in ("uint16", "single", "float32")
    return single and np.size(background) <= 1 and not debug


def half_on_gpu(v: Any, method: str, data: Any, debug: bool, background: Any) -> bool:
    """whether a decon of ``data`` (an array or a tile in GPU memory) runs on half spectra where
    it runs on a GPU: ``v`` (None: the method's default) is 'half' and the kernels take the call
    (uint16 or single 2D or 3D data of at least 2 elements along y and x, a scalar background, no
    debug output)"""
    if method not in ("omw", "simplified") or resolve(v, method) != "half":
        return False
    from petakit5d.decon.rl_gpu import use_gpu_kernels

    # (the CPU's half-spectrum kernels take no single row or column: a call with use_gpu None can
    # end on the CPU)
    if min(data.shape[-2:], default=0) < 2:
        return False
    return use_gpu_kernels(None, method, data, bool(debug), background)[1]
