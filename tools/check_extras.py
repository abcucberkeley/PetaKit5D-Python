"""Whether every extra of pyproject.toml can be installed on every Python and system it is for.

    python -m pip install uv
    python tools/check_extras.py [--python 3.11 ...] [--extra formats ...] [--latest]

Resolves the package's dependencies, alone and with each extra, for each Python of the classifiers
and each system of the release wheels (macOS 13), against the index, wheels only, with environment
markers evaluated for that Python and system. ``pip install "petakit5d[extra]"`` there can choose
otherwise in one case: where a package's newest release has only a source distribution, pip tries
to build it, and this takes the newest one with a wheel.
Nothing is downloaded but metadata, and nothing is built or installed. Needs the network and uv (pip
evaluates markers for the running Python only, so it would need every Python). The extras and the
Pythons come from pyproject.toml, so a new one is checked without a change here.

By default it resolves on PyPI as it was at ``AS_OF``, and CI's lint job runs it so: a commit then
passes or fails for what is in this repository, not for what someone else uploaded since.
``--latest`` takes PyPI as it is now, as a user's pip does: run it before each release, then raise
``AS_OF`` to the time of that run, before the release commit (docs/release.md). Raise it too when a
requirement needs a release newer than it.

Exit status: 0 when everything resolves; 1 with uv's reason for each that does not; 2 when uv is
missing; 3 when there was no answer, twice (uv could not fetch a page or a file, was refused, got
no JSON, or did not end within 2 minutes): that says nothing about the extras. Any other failure of
uv is 1, a malformed requirement among them.

(The ``formats`` extra of 1.0.0rc3 had requirements that need Python 3.12 and could not be
installed on 3.11.)
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import subprocess
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# what was on PyPI at this time is what CI resolves with (see above)
AS_OF = "2026-12-23T21:00:30Z"
SYSTEMS = {
    "Linux": "x86_64-manylinux_2_28",
    "macOS": "aarch64-apple-darwin",
    "Windows": "x86_64-pc-windows-msvc",
}
# extras that are not for a system: NVIDIA has no CUDA packages for macOS
NOT_FOR = {("gpu", "macOS")}
# uv's messages when the index gave no answer. Its exit status does not tell: 1 for a refused
# request and a missing metadata file, 2 for a malformed pyproject.toml
NO_ANSWER = (
    "Failed to fetch",
    "error sending request",
    "Received some unexpected JSON",
    "(401 Unauthorized)",
    "403 Forbidden",
)
# seconds for one resolution: a hang, tried twice, ends within the lint job's limit
TIMEOUT = 120


def resolve(cmd: list[str]) -> tuple[bool | None, str]:
    """whether uv resolved it, and its message; None when it had no answer, after one retry"""
    # (a date in the environment would hold for --latest too)
    env = {k: v for k, v in os.environ.items() if k != "UV_EXCLUDE_NEWER"}
    env["MACOSX_DEPLOYMENT_TARGET"] = "13.0"  # the oldest macOS of the wheels
    message = ""
    for attempt in range(2):
        if attempt:
            time.sleep(10)
        try:
            r = subprocess.run(
                cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=TIMEOUT
            )
        except subprocess.TimeoutExpired:
            message = f"uv did not end within {TIMEOUT} seconds"
            continue
        message = r.stderr
        if r.returncode == 0 or not any(m in message for m in NO_ANSWER):
            return r.returncode == 0, message
    return None, message


def main() -> int:
    with open(ROOT / "pyproject.toml", "rb") as f:
        project = tomllib.load(f)["project"]
    pythons = [
        m[1]
        for c in project["classifiers"]
        if (m := re.fullmatch(r"Programming Language :: Python :: (3\.\d+)", c))
    ]
    extras = list(project["optional-dependencies"])
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--python", nargs="+", default=pythons, metavar="X.Y")
    ap.add_argument("--extra", nargs="+", default=["", *extras], choices=["", *extras])
    ap.add_argument("--latest", action="store_true", help=f"PyPI as it is now, not at {AS_OF}")
    a = ap.parse_args()
    when = [] if a.latest else ["--exclude-newer", AS_OF]
    index = "PyPI as it is now" if a.latest else f"PyPI as of {AS_OF}"
    if importlib.util.find_spec("uv") is None:
        print("check_extras: needs uv (python -m pip install uv)", file=sys.stderr)
        return 2
    n, bad = 0, 0
    for extra in a.extra:
        for python in a.python:
            for system, platform in SYSTEMS.items():
                if (extra, system) in NOT_FOR:
                    continue
                cmd = [sys.executable, "-m", "uv", "pip", "compile", "pyproject.toml", "--quiet"]
                cmd += ["--python-version", python, "--python-platform", platform]
                cmd += [*when, "--only-binary", ":all:", *(["--extra", extra] if extra else [])]
                resolved, message = resolve(cmd)
                name = f"petakit5d[{extra}]" if extra else "petakit5d"
                if resolved is None:
                    print(
                        f"check_extras: no answer for {name} on Python {python}, {system}, twice: "
                        "is the network or PyPI down? This is no verdict on the extras (uv's "
                        f"message follows).\n{message}"
                    )
                    return 3
                n += 1
                if not resolved:
                    bad += 1
                    print(f"{name} can't be installed on Python {python}, {system}:\n{message}")
    print(f"check_extras: {n} resolutions, {bad} failed ({index})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
