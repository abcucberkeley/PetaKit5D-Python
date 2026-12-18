"""MATLAB's defaults for oracle calls where the port's defaults differ on purpose (parity rows DC2,
DC3): the comparisons with MATLAB give the port MATLAB's values for what a case leaves out."""

from __future__ import annotations

from typing import Any

from petakit5d.decon.defaults import MATLAB_ITERATIONS, MATLAB_METHOD

__all__ = ["matlab_values"]


def matlab_values(*args: Any, method: str | None = MATLAB_METHOD, **kw: Any) -> dict[str, Any]:
    """MATLAB's decon defaults, as MATLAB-name keywords, for what a MATLAB-name call leaves out:
    its name-value ``args`` and keywords ``kw`` without 'RLMethod' get ``method`` (None: MATLAB's
    default is the port's, as RLdecon's 'omw'), without 'deconIter' 15 (names in any case)"""
    names = {a.lower() for a in args if isinstance(a, str)} | {k.lower() for k in kw}
    out: dict[str, Any] = {}
    if method is not None and "rlmethod" not in names:
        out["RLMethod"] = method
    if "deconiter" not in names:
        out["deconIter"] = MATLAB_ITERATIONS
    return out
