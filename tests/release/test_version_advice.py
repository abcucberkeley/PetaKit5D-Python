"""The install advice, ``"petakit5d>=<candidate>"``, against the version: a candidate's texts name
that candidate, a release's none (docs/release.md, the checklist's version step)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("name", ["README.md", "docs/guide/install.md", "AGENTS.md"])
def test_install_advice_names_the_version(name):
    text = (ROOT / "src" / "petakit5d" / "_version.py").read_text(encoding="utf-8")
    version = re.search(r'__version__ = "([^"]+)"', text)[1]
    if "dev" in version:
        pytest.skip("between releases the texts name the last one")
    named = re.findall(
        r"petakit5d(?:\[[\w,]+\])?>=([\w.]+)", (ROOT / name).read_text(encoding="utf-8")
    )
    assert set(named) == ({version} if "rc" in version else set())
