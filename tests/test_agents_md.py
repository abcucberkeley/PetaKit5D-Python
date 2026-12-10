"""AGENTS.md, the instructions for coding agents at the repository's root, against the repository:
tools/check_agents_md.py must find nothing in it (the paths, variables, modules, markers, extras,
scripts and workflows it names exist, and its release line is the version)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "check_agents_md.py"


def _git_works() -> bool:
    """whether git can list the files here (not in a copy of a worktree whose .git file points
    to a folder that isn't there, as in the CI-like container, nor without git)"""
    try:
        r = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and r.stdout.strip() == "true"


def test_agents_md_matches_the_repository():
    # (outside a Git checkout, such as an unpacked source distribution without .github/, the
    # files the file names are not all there; the check itself refuses a checkout git can't
    # read, and CI's lint job runs it on GitHub's checkout)
    if not (ROOT / ".git").exists() or not (ROOT / "AGENTS.md").is_file() or not _git_works():
        pytest.skip("not a usable Git checkout of the repository")
    r = subprocess.run(
        [sys.executable, str(TOOL), "--root", str(ROOT)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.rstrip().endswith("no findings"), r.stdout
