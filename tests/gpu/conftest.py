"""The stand-in tests of tests/gpu run with fixed library failure semantics (cpp-tiff's and
cpp-zarr's GpuError present, as from 1.9.0, rc2's floor), not with whatever cpp-tiff and cpp-zarr
pip installed; a test sets other semantics with ``gpu_io_helpers.library_semantics``. The GPU
tests (marker ``gpu``) use the installed libraries' own classes."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gpu_io_helpers as H  # noqa: E402


@pytest.fixture(autouse=True)
def _library_semantics(request, monkeypatch):
    if request.node.get_closest_marker("gpu") is None:
        H.library_semantics(monkeypatch, H.STAND_IN_SEMANTICS)
    yield
