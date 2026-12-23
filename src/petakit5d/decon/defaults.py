"""The deconvolution's default method and number of iterations (parity row DC3).

The port's decon functions default to OMW, the lab's method, where MATLAB's wrappers default to
RL 'simplified' (the user's decision of 2026-12-17). The number of iterations defaults by the
method: 2 for OMW (MATLAB's demo_RL_deconvolution, demo_large_scale_processing and
demo_useful_tools' first decon, and the lab's pipeline, run OMW with 2), MATLAB's 15 for the
others ('simplified', 'original', 'cudagen'). A value the caller gives always wins.

Each function that takes ``rl_method`` and ``decon_iter`` resolves them once, where the call
enters it (``resolve``), and passes the resolved values on explicitly (to its tasks' function
strings, ``call.json``, the block tasks and ``parameters.json``), so what is recorded is what ran.
MATLAB's result needs ``rl_method='simplified'``, ``decon_iter=15`` and ``fft_padding='none'``
(RLdecon, ``rl_decon_file``, whose MATLAB default method is 'omw': ``decon_iter=15``,
``fft_padding='none'`` and, on a GPU, ``gpu_spectra='full'``).
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "DEFAULT_METHOD",
    "ITERATIONS_BY_METHOD",
    "MATLAB_ITERATIONS",
    "MATLAB_METHOD",
    "METHOD_DIFFERS",
    "ITERATIONS_DIFFERS",
    "default_iterations",
    "resolve",
]

# THE DEFAULTS (the user, 2026-12-17): OMW; its iterations 2, the other methods' MATLAB's 15
DEFAULT_METHOD = "omw"
ITERATIONS_BY_METHOD: dict[str, int] = {"omw": 2}
# MATLAB's defaults (XR_decon_data_wrapper, XR_RLdeconFrame3D, the large-file functions)
MATLAB_METHOD = "simplified"
MATLAB_ITERATIONS = 15

# the registry's notes (Param(differs=...)), the same in every decon function
METHOD_DIFFERS = (
    "the port's default is OMW, the lab's method (parity row DC3); MATLAB's result needs "
    "'simplified' with 15 iterations and fft_padding 'none'"
)
ITERATIONS_DIFFERS = "None: by the method, 2 for OMW and 15 for the others (parity row DC3)"


def default_iterations(method: Any) -> int:
    """the number of iterations a decon with ``method`` runs when none is given: 2 for OMW (in
    any case), 15 for the others"""
    return ITERATIONS_BY_METHOD.get(str(method).lower(), MATLAB_ITERATIONS)


def _given(v: Any) -> bool:
    """a value given: not None and not empty of any shape (MATLAB's isempty: [] and 1x0 are
    'not given')"""
    import numpy as np

    return not (v is None or np.size(v) == 0)


def resolve(rl_method: Any, decon_iter: Any) -> tuple[Any, Any]:
    """(method, iterations) a call runs: ``rl_method`` (None: ``DEFAULT_METHOD``), and
    ``decon_iter`` as given, or for None or empty the method's default (``default_iterations``)"""
    method = DEFAULT_METHOD if rl_method is None else rl_method
    if not _given(decon_iter):
        decon_iter = default_iterations(method)
    return method, decon_iter
