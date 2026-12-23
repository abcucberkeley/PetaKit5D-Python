"""The spectra of the deconvolution's FFTs on a GPU (``gpu_spectra``, Python-only; parity row
DC4).

``'half'``: the iterations run on half spectra (real-to-complex FFTs, the kernels of MATLAB's
decon_lucy_rfft_gpu_mex: ``kernels.decon_gpu.LucyRFFTGPU``), which hold everything the full
spectrum of real data does: half the FFT work and about two thirds of the GPU memory. The same
arithmetic up to its rounding, so the results differ in their last bits: of two real timepoints'
uint16 results 2 and 4 voxels in a million, by one count (OMW, 2 iterations). The brighter the data
and the more iterations, the more (parity row DC4's table).

``'full'``: MATLAB's gpuArray loop on full complex spectra, its default on the GPU (MATLAB's bits).

None (the default everywhere): ``'full'``. In the in-place large-file decon on a GPU
(``decon_large_in_place``) the methods in ``HALF_BY_DEFAULT`` (none) would run on half spectra;
its controller resolves the option and passes it to its block tasks, so a task's record says
what it runs.

With the methods 'original' and 'cudagen', which have no such FFTs, ``'half'`` is an error. It has
no effect on the CPU, whose decon runs on half spectra already (MATLAB's default there), nor
where the half-spectrum kernels don't take the data (double data, a background per voxel, debug
output): those run on full spectra.
"""

from __future__ import annotations

from typing import Any

from petakit5d.params import Param

__all__ = [
    "GPU_SPECTRA_PARAM",
    "HALF_BY_DEFAULT",
    "MODES",
    "check_gpu_spectra",
    "half_on_gpu",
    "resolve_in_place",
]

MODES = ("half", "full")
# THE DEFAULT of the in-place large-file decon on a GPU (gpu_spectra None): 'half' for the methods
# listed here (none), 'full' (MATLAB's loop) for the others
HALF_BY_DEFAULT: tuple[str, ...] = ()
_BAD = "petakit5d:decon:gpuSpectra"

# the registry's declaration, the same in every decon function that takes it
GPU_SPECTRA_PARAM = Param(
    "gpuSpectra",
    None,
    "The spectra of the deconvolution's FFTs on a GPU ('omw' and 'simplified'): 'half' (real FFTs: "
    "half the FFT work, about two thirds of the GPU memory; the last bits differ, a few uint16 "
    "voxels in a million by 1 for usual data, more for very bright data or many iterations: parity "
    "row DC4) or 'full' or None (MATLAB's loop, its bits). No effect on the CPU, which runs on "
    "half spectra already.",
    python_only=True,
)


class GPUSpectraError(ValueError):
    def __init__(self, message: str):
        super().__init__(message)
        self.identifier = _BAD


def check_gpu_spectra(v: Any, method: str | None = None) -> str | None:
    """the mode in lower case: 'half' or 'full' (any case), or None (the function's default);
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


def resolve_in_place(v: Any, method: str) -> str:
    """the mode the in-place large-file decon with ``method`` runs its GPU batches with: ``v``, or
    for None the default of ``HALF_BY_DEFAULT``"""
    v = check_gpu_spectra(v, method)
    if v is None:
        return "half" if str(method).lower() in HALF_BY_DEFAULT else "full"
    return v


def half_on_gpu(v: Any, method: str, data: Any, debug: bool, background: Any) -> bool:
    """whether a decon of ``data`` (an array or a tile in GPU memory) runs on half spectra where
    it runs on a GPU: ``v`` is 'half' and the kernels take the call (uint16 or single 2D or 3D
    data of at least 2 elements along y and x, a scalar background, no debug output)"""
    if v != "half" or method not in ("omw", "simplified"):
        return False
    from petakit5d.decon.rl_gpu import use_gpu_kernels

    # (the CPU's half-spectrum kernels take no single row or column: a call with use_gpu None can
    # end on the CPU)
    if min(data.shape[-2:], default=0) < 2:
        return False
    return use_gpu_kernels(None, method, data, bool(debug), background)[1]
