"""The check of AGENTS.md (tools/check_agents_md.py) on a small project laid out here: the clean
file passes, and each planted error is found under its code."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[2] / "tools" / "check_agents_md.py"


def _tool():
    spec = importlib.util.spec_from_file_location("pk5d_check_agents_md", TOOL)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


cam = _tool()

# a project with a package, a command, two extras, two markers, a CMake option and a workflow
FILES = {
    "pyproject.toml": """\
[project]
name = "demo"
dynamic = ["version"]

[project.scripts]
demo = "demo.cli:main"
demo-batch = "demo.cli:batch"

[project.optional-dependencies]
gpu = ["cupy"]
test = ["pytest"]

[tool.pytest.ini_options]
markers = [
    "gpu: needs a GPU",
    "slow: takes long",
    "oracle: compares with references",
]
""",
    "CMakeLists.txt": 'option(DEMO_BUILD_TESTS "the C++ tests" OFF)\n',
    "src/demo/__init__.py": "",
    "src/demo/_version.py": '__version__ = "2.1.0"\n',
    "src/demo/cli.py": "def main(): ...\ndef batch(): ...\n",
    "src/demo/io.py": "def read_tiff(path): ...\ndef write_tiff(path, a): ...\n",
    "src/demo/gpu/__init__.py": "",
    "src/demo/gpu/selftest.py": "def main(): ...\n",
    "src/demo/settings.py": 'import os\nCACHE = os.environ.get("DEMO_CACHE_DIR")\n',
    "docs/guide/install.md": "# Install\n",
    "tools/gen_list.py": "",
    "tests/test_io.py": "",
    ".github/workflows/ci.yml": "name: CI\n",
}

AGENTS = """\
# demo: instructions for coding agents

> **Keep this file current.** A change to anything here updates it in the same commit.
>
> Checked against release `2.1.0`.

## What this is

A demo package. Docs: `docs/guide/install.md`.

## Use it

### Install and check

```sh
pip install demo
pip install ".[gpu]"
demo --version
```

The commands `demo` and `demo-batch`. Extras: `gpu`, `test`.

### Main entry points

```python
from demo.io import read_tiff, write_tiff
```

Also `demo.io.write_tiff`.

### Environment variables and settings

`DEMO_CACHE_DIR`: the cache. `OMP_NUM_THREADS` is not read.

### GPU

Check it: `python -m demo.gpu.selftest`.

### Limits and pitfalls

None.

## Work on it

### Layout

```text
src/demo/    the package
tests/       pytest
```

### Build

```sh
cmake -S . -B build -DDEMO_BUILD_TESTS=ON
```

### Test

```sh
python -m pytest -m slow
python tools/gen_list.py --check
```

Markers: `gpu`, `slow`, `oracle`.

### Tests that CI does not run

`python -m pytest -m gpu`.

### CI

`.github/workflows/ci.yml` runs the tests.

### Conventions

None.

### Releases

None.

## Never

- Never tag.

<!-- agents-md: template 1; modules: gpu -->
"""

# name: (text to replace, its replacement, the code of the finding, or None for a clean result)
CASES = {
    "clean": (None, None, None),
    "path": ("`docs/guide/install.md`", "`docs/guide/instal.md`", "R1"),
    "bare_file_name": ("`.github/workflows/ci.yml` runs", "`ci.yml` and `cd.yml` run", "R1"),
    "tool_in_a_command": ("python tools/gen_list.py", "python tools/gen_lists.py", "R1"),
    "layout_first_column": ("tests/       pytest", "test/        pytest", "R1"),
    "variable": ("`DEMO_CACHE_DIR`: the", "`DEMO_CACHE_FOLDER`: the", "R2"),
    "common_variable": ("`OMP_NUM_THREADS`", "`OMP_PROC_BIND`", None),
    "module": ("-m demo.gpu.selftest", "-m demo.gpu.selfcheck", "R3"),
    "dotted_name": ("`demo.io.write_tiff`", "`demo.io.write_tiffs`", "R3"),
    "import_line": ("import read_tiff, write_tiff", "import read_tif, write_tiff", "R3"),
    "marker": ("pytest -m slow", "pytest -m long", "R4"),
    "extra": ('".[gpu]"', '".[cuda]"', "R4"),
    "cmake_option": ("-DDEMO_BUILD_TESTS=ON", "-DDEMO_BUILD_TEST=ON", "R4"),
    "script_not_named": ("and `demo-batch`", "and demo-batch", "C1"),
    "extra_not_named": ("Extras: `gpu`, `test`.", "Extras: `gpu`.", "C1"),
    "marker_not_named": ("`slow`, `oracle`.", "`slow`.", "C1"),
    "workflow_not_named": ("`.github/workflows/ci.yml` runs", "The workflow runs", "C1"),
    "release_line": ("release `2.1.0`", "release `2.0.0`", "C2"),
    "release_line_with_v": ("release `2.1.0`", "release `v2.1.0`", None),
    "keep_sentence": ("**Keep this file current.**", "**Keep this file up to date.**", "F1"),
    "core_heading": ("### Limits and pitfalls", "### Limits", "F2"),
    "heading_order": ("### Build\n", "### Test\n", "F2"),
    "module_heading_missing": ("### GPU\n", "### Graphics\n", "F2"),
    "module_not_declared": ("modules: gpu -->", "modules: none -->", "F2"),
    "module_unknown": ("modules: gpu -->", "modules: gpu cloud -->", "F2"),
    "no_declaration": ("<!-- agents-md: template 1; modules: gpu -->\n", "", "F2"),
    "template_version": ("agents-md: template 1;", "agents-md: template 7;", "F2"),
    "at_outside_code": ("A demo package.", "A demo package. See @README.md.", "F4"),
    "at_in_code": ("A demo package.", "A demo package. See `@README.md`.", None),
    "home_folder": ("A demo package.", "A demo package in /" + "home/someone/demo.", "F6"),
    "private_address": ("A demo package.", "A demo package on 192.168.1.20.", "F6"),
    "e_mail_address": ("A demo package.", "A demo package: write to someone@example.org.", "F6"),
    "ssh_clone_address": (
        "A demo package.",
        "A demo package: `git clone git@example.org:x/demo`.",
        None,
    ),
    "e_mail_ignored": (
        "A demo package.",
        "A demo package: write to someone@example.org.\n"
        "<!-- check-agents-md: ignore someone@example.org -->",
        None,
    ),
    "at_in_parentheses": ("A demo package.", "A demo package (@README.md).", "F4"),
    "inline_index_not_an_extra": ("A demo package.", "A demo package: `vol[0]` is a plane.", None),
    "names_in_a_command_block": (
        "The commands `demo` and `demo-batch`. Extras: `gpu`, `test`.\n",
        '```sh\ndemo-batch --help\npip install "demo[gpu,test]"\n```\n',
        None,
    ),
    "maven_and_cmake_variables": (
        "cmake -S . -B build -DDEMO_BUILD_TESTS=ON\n",
        "cmake -S . -B build -DDEMO_BUILD_TESTS=ON -DCMAKE_TOOLCHAIN_FILE=tc.cmake\n"
        "mvn -DskipTests package\n",
        None,
    ),
    "wrapped_inline_code": (
        "None.\n\n### Releases",
        "Run `python\ntools/gen_lists.py`.\n\n### Releases",
        "R1",
    ),
    "shell_block_path": (
        "```sh\npython -m pytest",
        "```shell\npython tools/gone.py\n```\n\n```sh\npython -m pytest",
        "R1",
    ),
    "shell_block_variable": (
        "```sh\npython -m pytest",
        "```shell\nexport DEMO_GONE=1\n```\n\n```sh\npython -m pytest",
        "R2",
    ),
    "nested_fence": (
        "## Never\n",
        "## Never\n\n````markdown\n```sh\npython tools/not_here.py\n```\n````\n",
        None,
    ),
    "ignored": (
        "`docs/guide/install.md`.\n",
        "`docs/guide/instal.md`.\n<!-- check-agents-md: ignore docs/guide/instal.md -->\n",
        None,
    ),
}


def _project(root: Path, agents: str = AGENTS, extra: dict[str, str] | None = None) -> Path:
    for name, text in {**FILES, "AGENTS.md": agents, **(extra or {})}.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8", newline="\n")
    return root


def _run(root: Path, capsys) -> tuple[int, set[str], str]:
    rc = cam.main(["--root", str(root), "-q"])
    out = capsys.readouterr().out
    codes = {ln[:2] for ln in out.splitlines() if ln[2:4] == ": "}
    return rc, codes, out


@pytest.fixture(autouse=True)
def _no_site_pattern(monkeypatch):
    monkeypatch.delenv("AGENTS_MD_SITE_PATTERN", raising=False)


@pytest.mark.parametrize("name", list(CASES))
def test_planted_error_is_found(tmp_path, capsys, name):
    old, new, code = CASES[name]
    text = AGENTS if old is None else AGENTS.replace(old, new)
    assert old is None or text != AGENTS, f"{name}: the case does not apply"
    rc, codes, out = _run(_project(tmp_path, text), capsys)
    if code is None:
        assert (rc, codes) == (0, set()), out
    else:
        assert rc == 1 and code in codes, out


def _padded(lines: int) -> str:
    """The file with that many more lines."""
    return AGENTS.replace("None.\n\n## Work", "None.\n" + "- a line\n" * lines + "\n## Work")


def test_size_limit(tmp_path, capsys):
    rc, codes, out = _run(_project(tmp_path, _padded(230)), capsys)
    assert rc == 1 and codes == {"F3"}, out


def test_note_above_the_target(tmp_path, capsys):
    rc = cam.main(["--root", str(_project(tmp_path, _padded(140)))])
    out = capsys.readouterr().out
    assert rc == 0 and "note: " in out and "above the target of 200" in out, out


@pytest.mark.parametrize(
    "name", ["CLAUDE.md", ".claude/CLAUDE.md", "CLAUDE.local.md", "AGENTS.override.md"]
)
def test_file_that_hides_agents_md(tmp_path, capsys, name):
    rc, codes, out = _run(_project(tmp_path, extra={name: "notes\n"}), capsys)
    assert rc == 1 and codes == {"F5"}, out


def test_claude_md_that_imports_agents_md_only_at_the_root(tmp_path, capsys):
    # (an import resolves from the importing file's folder: .claude/AGENTS.md does not exist)
    extra = {".claude/CLAUDE.md": "@AGENTS.md\n"}
    rc, codes, out = _run(_project(tmp_path, extra=extra), capsys)
    assert rc == 1 and codes == {"F5"}, out


def test_claude_md_that_imports_agents_md(tmp_path, capsys):
    rc, codes, out = _run(_project(tmp_path, extra={"CLAUDE.md": "@AGENTS.md\n\nnotes\n"}), capsys)
    assert (rc, codes) == (0, set()), out


@pytest.mark.parametrize("name", ["bigiron7", "BigIron7"])
def test_site_pattern(tmp_path, capsys, monkeypatch, name):
    monkeypatch.setenv("AGENTS_MD_SITE_PATTERN", r"bigiron\d+")
    text = AGENTS.replace("A demo package.", f"A demo package, tried on {name}.")
    rc, codes, out = _run(_project(tmp_path, text), capsys)
    assert rc == 1 and codes == {"F6"}, out


def test_bad_site_pattern_is_a_usage_error(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("AGENTS_MD_SITE_PATTERN", "bigiron(")
    assert cam.main(["--root", str(_project(tmp_path)), "-q"]) == 2
    assert "AGENTS_MD_SITE_PATTERN" in capsys.readouterr().err


def test_filterwarnings_are_not_markers(tmp_path, capsys):
    pyproject = FILES["pyproject.toml"].replace(
        "markers = [",
        'filterwarnings = [\n    "ignore::DeprecationWarning",\n    "default:x:UserWarning",\n]\n'
        "markers = [",
    )
    rc, codes, out = _run(_project(tmp_path, extra={"pyproject.toml": pyproject}), capsys)
    assert (rc, codes) == (0, set()), out


@pytest.mark.parametrize("line, code", [("2.1.0", None), ("2.0.0", "C2")])
def test_static_version_in_pyproject(tmp_path, capsys, line, code):
    pyproject = FILES["pyproject.toml"].replace('dynamic = ["version"]', 'version = "2.1.0"')
    extra = {
        "pyproject.toml": pyproject,
        "src/demo/_version.py": "",
        "src/demo/settings.py": FILES["src/demo/settings.py"],
    }
    root = _project(tmp_path, AGENTS.replace("release `2.1.0`", f"release `{line}`"), extra)
    (root / "src/demo/_version.py").unlink()
    rc, codes, out = _run(root, capsys)
    assert codes == ({code} if code else set()), out


def test_git_failure_is_a_usage_error(tmp_path, capsys):
    root = _project(tmp_path, extra={".git": "gitdir: does-not-exist\n"})
    assert cam.main(["--root", str(root), "-q"]) == 2
    assert "git ls-files" in capsys.readouterr().err


def test_walk_mode_skips_hidden_folders(tmp_path, capsys):
    # the variable is named only in an environment's file, which walk mode does not read
    extra = {".venv/lib/settings.py": 'X = "DEMO_OTHER_DIR"\n'}
    text = AGENTS.replace("`OMP_NUM_THREADS` is not read.", "`DEMO_OTHER_DIR` too.")
    rc = cam.main(["--root", str(_project(tmp_path, text, extra))])
    out = capsys.readouterr().out
    assert rc == 1 and "walk mode" in out and "R2: environment variable DEMO_OTHER_DIR" in out, out


def test_dev_version_needs_no_release_line(tmp_path, capsys):
    root = _project(tmp_path, extra={"src/demo/_version.py": '__version__ = "2.2.0.dev0"\n'})
    rc, codes, out = _run(root, capsys)
    assert (rc, codes) == (0, set()), out


def test_missing_file(tmp_path, capsys):
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    assert cam.main(["--root", str(tmp_path)]) == 2
