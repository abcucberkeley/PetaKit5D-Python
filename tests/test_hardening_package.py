"""Tests of the package as a whole: its lazy imports (the mutation campaign asked for them: E06,
docs/hardening.md) and the SciPy and NumPy functions it calls."""

import importlib
import re
from pathlib import Path

import pytest

import petakit5d


def test_a_subpackage_whose_dependency_is_missing_raises_that(monkeypatch):
    real = importlib.import_module

    def fake(name, *a, **k):
        if name == "petakit5d.hardening_probe":
            raise ModuleNotFoundError("No module named 'missing_dep'", name="missing_dep")
        return real(name, *a, **k)

    monkeypatch.setattr(importlib, "import_module", fake)
    with pytest.raises(ModuleNotFoundError, match="missing_dep"):
        petakit5d.__getattr__("hardening_probe")
    with pytest.raises(AttributeError, match="no attribute 'no_such_subpackage'"):
        petakit5d.__getattr__("no_such_subpackage")


# SciPy 2.0 deprecates its sparse matrix classes and the functions that return them, NumPy (2.5.5
# and newer) these functions; the names on the right do the same in every supported release
_OLD_NAMES = re.compile(
    r"\b(?:sp|sparse)\."
    r"(?:(?:bsr|coo|csc|csr|dia|dok|lil)_matrix|(?:diags|identity|eye|bmat|rand|random)(?=\())"
    r"|\bnp\.(?:fix|isfortran)(?=\()"
)


def test_no_deprecated_scipy_or_numpy_name_is_called():
    """only read_mat's values are SciPy's matrices (its documented type)"""
    root = Path(petakit5d.__file__).parent
    found = {}
    for path in sorted(root.rglob("*.py")):
        for line in path.read_text(encoding="utf-8").splitlines():
            hits = _OLD_NAMES.findall(line.split("#")[0])
            if hits:
                found.setdefault(path.relative_to(root).as_posix(), []).append(line.strip())
    allowed = found.pop("io/matfile.py", [])
    assert not found
    # (the module's docstring, and the two readers)
    assert len(allowed) == 3 and sum(x.startswith("return") for x in allowed) == 2, allowed
