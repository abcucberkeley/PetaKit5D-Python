"""tools/check_extras.py's exit statuses, on uv's messages (uv 0.14.0's, shortened; no network): no
answer from the index is 3, after one retry, and any other failure 1."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[2] / "tools" / "check_extras.py"
URL = "https://pypi.org/simple/numpy/"
NO_SOLUTION = "error: No solution found when resolving dependencies\n  cause: Because "

NO_ANSWER = {
    "dns": f"error: Request failed after 3 retries\n  cause: Failed to fetch: {URL}",
    "503": f"error: Failed to fetch: {URL}\n  cause: HTTP status server error (503)",
    "metadata 404": "error: Failed to fetch: https://files.pythonhosted.org/a.whl.metadata\n"
    "  cause: HTTP status client error (404 Not Found)",
    "not JSON": f"error: Received some unexpected JSON from `{URL}`",
    "401": NO_SOLUTION + "numpy was not found in the package registry\n\nhint: An index URL "
    "could not be queried due to a lack of valid authentication credentials (401 Unauthorized)",
    "403": NO_SOLUTION + "numpy was not found in the package registry\n\nhint: An index "
    "returned a 403 Forbidden error.",
}
FAILED = {
    "no solution": (1, NO_SOLUTION + "czifile>=2026.11.12 depends on Python>=3.12"),
    "no such package": (1, NO_SOLUTION + "numpi was not found in the package registry"),
    "malformed requirement": (2, "error: Building source distributions is disabled"),
    "unknown": (2, "error: something new"),
}


@pytest.fixture
def run(monkeypatch, capsys):
    """run(*results): main()'s exit status, uv's calls and the output, uv giving ``results`` in turn
    (an exit status and a message, or an exception), the last one from then on"""
    spec = importlib.util.spec_from_file_location("check_extras", TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)

    def run(*results, args=()):
        calls = []

        def uv(cmd, **kw):
            r = results[min(len(calls), len(results) - 1)]
            calls.append((cmd, kw))
            if isinstance(r, Exception):
                raise r
            return subprocess.CompletedProcess(cmd, r[0], "", r[1])

        with monkeypatch.context() as m:
            m.setattr(tool.importlib.util, "find_spec", lambda name: spec)  # uv is installed
            m.setattr(tool.subprocess, "run", uv)
            m.setattr(tool.time, "sleep", lambda s: None)
            m.setattr(
                "sys.argv", ["check_extras.py", "--extra", "formats", "--python", "3.11", *args]
            )
            status = tool.main()
        return status, calls, capsys.readouterr().out

    return run


@pytest.mark.parametrize("uv_status", [1, 2])
@pytest.mark.parametrize("message", NO_ANSWER.values(), ids=NO_ANSWER)
def test_no_answer_is_3(run, message, uv_status):
    status, calls, out = run((uv_status, message))
    assert status == 3 and len(calls) == 2
    assert "no verdict on the extras" in out and "can't be installed" not in out and message in out


def test_a_hang_is_3(run):
    status, calls, _ = run(subprocess.TimeoutExpired("uv", 120))
    assert status == 3 and len(calls) == 2
    assert calls[0][1]["timeout"] * 2 < 600  # within the lint job's limit


@pytest.mark.parametrize("result", FAILED.values(), ids=FAILED)
def test_other_failures_are_1(run, result):
    status, calls, out = run(result)
    assert status == 1 and len(calls) == 3  # one for each system, none twice
    assert "petakit5d[formats] can't be installed on Python 3.11, macOS" in out and result[1] in out


def test_one_lost_answer_is_tried_again(run):
    status, calls, _ = run((2, NO_ANSWER["dns"]), (0, ""))
    assert status == 0 and len(calls) == 4


def test_the_date_and_the_macos_target(run, monkeypatch):
    monkeypatch.setenv("UV_EXCLUDE_NEWER", "2026-01-01")
    _, calls, _ = run((0, ""))
    assert all("--exclude-newer" in cmd for cmd, _ in calls)
    _, calls, _ = run((0, ""), args=["--latest"])
    assert not any("--exclude-newer" in cmd for cmd, _ in calls)
    for _, kw in calls:
        assert "UV_EXCLUDE_NEWER" not in kw["env"]
        assert kw["env"]["MACOSX_DEPLOYMENT_TARGET"] == "13.0"
