"""The check of AGENTS.md (tools/check_agents_md.py) on a small project laid out here: the clean
file passes, and each planted error is found under its code."""

from __future__ import annotations

import ast
import importlib.util
import shutil
import subprocess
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
    "CMakeLists.txt": (
        'option(DEMO_BUILD_TESTS "the C++ tests" OFF)\nadd_executable(demotool t.cpp)\n'
    ),
    "src/demo/__init__.py": "",
    "src/demo/_version.py": '__version__ = "2.1.0"\n',
    "src/demo/cli.py": """\
import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--version", action="version", version="2.1.0")
    p.add_argument("--out-dir")
    run = p.add_subparsers().add_parser("run")
    run.add_argument("--threads", type=int)


def batch(keep_going=False): ...
""",
    "src/demo/Prefs.java": """\
package org.bigiron7.demo;
class Prefs {
  static final String AXES = "demoapp.axisOrder";
  static final String RATE = "demoapp.rate." + "read";
  static boolean ahead = Boolean.parseBoolean(System.getProperty("demoapp.readAhead", "true"));
}
""",
    "src/demo/io.py": "def read_tiff(path): ...\ndef write_tiff(path, a): ...\n",
    "src/demo/gpu/__init__.py": "",
    "src/demo/gpu/selftest.py": "def main(): ...\n",
    "src/demo/settings.py": (
        'import os\nCACHE = os.environ.get("DEMO_CACHE_DIR")\nDOCS = "demo-bigiron7-docs"\n'
    ),
    "docs/guide/install.md": "# Install\n",
    "tools/gen_list.py": "",
    "VERSION.txt": "2.1.0\n",
    "requirements.txt": "numpy\n",
    "settings.json": "{}\n",
    "tests/test_io.py": 'ARGS = ["--hidden-opt"]\n',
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
    "own_extra_by_name": ('".[gpu]"', '"demo[cuda]"', "R4"),
    "extra_of_another_package": (
        "pip install demo\n",
        'pip install demo\npip install "cupy-cuda12x[ctk]"\n',
        None,
    ),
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
    # R1, check 2: names that must not exist, extensions, build and run outputs
    "never_line_names_hiding_files": (
        "- Never tag.",
        "- Never tag.\n"
        "- Never add a `.claude/CLAUDE.md`, `CLAUDE.local.md` or `AGENTS.override.md`.",
        None,
    ),
    "extension_alone": ("A demo package.", "A demo package. Its docs are `.md` files.", None),
    "build_and_install_folders": (
        "cmake -S . -B build -DDEMO_BUILD_TESTS=ON\n",
        "cmake -S . -B build -DDEMO_BUILD_TESTS=ON\ncmake --install build --prefix install\n"
        "```\n\nIt puts `install/lib` and `install/include`; the tests are `build/tests/`.\n\n"
        "```sh\npython tools/gen_list.py > out/list.txt\n",
        None,
    ),
    "output_does_not_cover_a_typo": (
        "python tools/gen_list.py --check\n",
        "python tools/gen_lists.py > tools/list.txt\n",
        "R1",
    ),
    "written_in_prose": (
        "None.\n\n## Work",
        "- Each run appends to `runs.txt` in the output folder.\n\n## Work",
        None,
    ),
    "written_in_prose_passive": (
        "None.\n\n## Work",
        "- `runs.txt` in the output folder is appended to on every run.\n\n## Work",
        None,
    ),
    "the_writer_after_a_passive_verb": (
        "None.\n\n## Work",
        "- `runs.txt` is written by `tools/gen_runs.py`.\n\n## Work",
        "R1",
    ),
    "written_folder_in_prose": (  # (only a bare file name is taken as written)
        "None.\n\n## Work",
        "- Each run writes `logs/run.log` in the output folder.\n\n## Work",
        "R1",
    ),
    "written_into_a_tracked_folder": (
        "None.\n\n## Work",
        "- Each run writes `src/demo/cache.py`.\n\n## Work",
        "R1",
    ),
    "make_sure_is_not_writing": (
        "None.\n\n## Work",
        "- Make sure `tols/gen_list.py` is run first.\n\n## Work",
        "R1",
    ),
    "named_before_the_verb": (
        "None.\n\n## Work",
        "- `requirments.txt` creates the environment.\n\n## Work",
        "R1",
    ),
    "the_writer_before_the_verb": (
        "None.\n\n## Work",
        "- `tool/gen_list.py` writes the list.\n\n## Work",
        "R1",
    ),
    "near_miss_after_a_verb_and_comma": (
        "None.\n\n## Work",
        "- Before creating a release, bump `VERSON.txt`.\n\n## Work",
        "R1",
    ),
    "near_miss_of_cmakelists": (
        "None.\n\n## Work",
        "- When creating a target, edit `CMakeList.txt`.\n\n## Work",
        "R1",
    ),
    "near_miss_after_a_verb": (
        "None.\n\n## Work",
        "- Downloads need `requirments.txt`.\n\n## Work",
        "R1",
    ),
    "near_miss_before_a_passive_verb": (
        "None.\n\n## Work",
        "- `settngs.json` is read, and the log is written next to it.\n\n## Work",
        "R1",
    ),
    "written_source_file": ("None.\n\n## Work", "- It writes `gen_lists.py`.\n\n## Work", "R1"),
    # outputs only of the commands that write them
    "glued_output_options": (
        "cmake -S . -B build -DDEMO_BUILD_TESTS=ON\n",
        "cmake -S . -B build -DDEMO_BUILD_TESTS=ON -DCMAKE_INSTALL_PREFIX=stage\n"
        "pip install --prefix=pyroot .\n```\n\n`stage/lib` and `pyroot/bin`.\n\n```sh\n",
        None,
    ),
    "unzip_overwrite_is_not_an_output": (
        "python tools/gen_list.py --check\n",
        "unzip -o data/sampel.zip\n",
        "R1",
    ),
    "make_B_is_not_an_output": (
        "python tools/gen_list.py --check\n",
        "make -B tols/gen_list.py\n",
        "R1",
    ),
    "linker_B_is_not_an_output": (
        "python tools/gen_list.py --check\n",
        "ld -shared -Bsymbolic x.o\n```\n\nSee `symbolic/x.py`.\n\n```sh\n",
        "R1",
    ),
    "tracked_folder_as_output": (
        "cmake -S . -B build -DDEMO_BUILD_TESTS=ON\n",
        "cmake -S . -B src -DDEMO_BUILD_TESTS=ON\n```\n\nSee `src/demo/gone.py`.\n\n```sh\n",
        "R1",
    ),
    "output_in_a_tracked_folder": (
        "python tools/gen_list.py --check\n",
        "python tools/gen_list.py > src/demo/listed.py\n",
        None,
    ),
    "output_in_a_tracked_folder_is_that_path_alone": (
        "python tools/gen_list.py --check\n",
        "python tools/gen_list.py > src/demo/listed.py\npython src/demo/listed2.py\n",
        "R1",
    ),
    "named_without_being_written": (
        "None.\n\n## Work",
        "- `runs.txt` lists the runs.\n\n## Work",
        "R1",
    ),
    # R5, check 2: long options of the project's commands
    "option": ("demo --version", "demo --verbose", "R5"),
    "option_with_hyphen_as_identifier": ("demo --version", "demo-batch --keep-going", None),
    "negated_option": ("demo --version", "demo-batch --no-keep-going", None),
    "option_with_value": ("demo --version", "demo --out-dir=/path/to/out", None),
    "subcommand_span": (
        "None.\n\n## Work",
        "```sh\ndemo run --threads 2\n```\n\n`run --threads 4` runs.\n\n## Work",
        None,
    ),
    "subcommand_span_typo": (
        "None.\n\n## Work",
        "```sh\ndemo run --threads 2\n```\n\n`run --thread 4` runs.\n\n## Work",
        "R5",
    ),
    "option_alone_beside_a_command": (
        "None.\n\n## Work",
        "```sh\ndemo run\n```\n\n- `--threadz N` (`run`) sets the threads.\n\n## Work",
        "R5",
    ),
    "option_alone_of_another_program": (
        "None.\n\n## Work",
        "- Clone with `--recurse-submodules`.\n\n## Work",
        None,
    ),
    "option_only_in_tests": ("demo --version", "demo --hidden-opt", "R5"),
    "option_of_python_m_package": ("demo --version", "python -m demo --verbose", "R5"),
    "option_of_cmake_target": (
        "cmake -S . -B build -DDEMO_BUILD_TESTS=ON\n",
        "cmake -S . -B build -DDEMO_BUILD_TESTS=ON\n./build/demotool --fast\n",
        "R5",
    ),
    "option_of_a_script_by_path": (
        "python tools/gen_list.py --check",
        "python tools/gen_list.py --chek",
        None,
    ),
    "option_ignored": (
        "demo --version",
        "demo --verbose\n<!-- check-agents-md: ignore --verbose -->",
        None,
    ),
    "options_from": (
        "demo --version",
        "demo --out-dir x\n<!-- check-agents-md: options-from src/demo/cli.py -->",
        None,
    ),
    "options_from_elsewhere": (
        "demo --version",
        "demo --out-dir x\n<!-- check-agents-md: options-from tools/gen_list.py -->",
        "R5",
    ),
    "options_from_missing": (
        "demo --version",
        "demo --version\n<!-- check-agents-md: options-from src/demo/gone.py -->",
        "R5",
    ),
    # R5, check 2: Java system properties and the settings table's dotted keys
    "property": (
        "`OMP_NUM_THREADS` is not read.",
        "`-Ddemoapp.readAhead=false` reads none ahead.",
        None,
    ),
    "property_typo": (
        "`OMP_NUM_THREADS` is not read.",
        "`-Ddemoapp.readAhed=false` reads none ahead.",
        "R5",
    ),
    "property_of_java": ("`OMP_NUM_THREADS` is not read.", "`-Djava.awt.headless=true`.", None),
    "settings_keys": (
        "`DEMO_CACHE_DIR`: the cache.",
        "| Name | Effect |\n|---|---|\n| `DEMO_CACHE_DIR` | the cache |\n"
        "| `demoapp.axisOrder` | a preference |\n| `demoapp.rate.*` | learned rates |\n",
        None,
    ),
    "settings_file_names_and_python_names": (
        "`DEMO_CACHE_DIR`: the cache.",
        "| Name | Effect |\n|---|---|\n| `DEMO_CACHE_DIR` | the cache |\n"
        "| `pyproject.toml` | the build |\n| `demo.io.read_tiff` | a reader |\n",
        None,
    ),
    "property_of_a_build_tool": (
        "python -m pytest -m slow\n",
        "python -m pytest -m slow\nmvn -Dgpg.skip=true -Denforcer.skip install\n",
        None,
    ),
    "properties_of_the_jvm_and_hosts": (
        "`OMP_NUM_THREADS` is not read.",
        "`java -Dhttps.proxyHost=proxy -Dplugins.dir=/opt/fiji/plugins -jar x.jar`.",
        None,
    ),
    "build_property_in_prose": (
        "`OMP_NUM_THREADS` is not read.",
        "`-Denforcer.skip=true` skips the enforcer.",
        None,
    ),
    "build_tool_after_an_assignment": (
        "python -m pytest -m slow\n",
        "python -m pytest -m slow\nMAVEN_OPTS=-Xmx2g mvn -Dgpg.skip=true install\n",
        None,
    ),
    "property_of_the_project_under_plugins": (
        "`OMP_NUM_THREADS` is not read.",
        "`-Dplugins.demo.mode=x` sets the mode.",
        "R5",
    ),
    "settings_key_typo": (
        "`DEMO_CACHE_DIR`: the cache.",
        "| Name | Effect |\n|---|---|\n| `DEMO_CACHE_DIR` | the cache |\n"
        "| `demoapp.axisOrdr` | a preference |\n",
        "R5",
    ),
}


def _project(root: Path, agents: str = AGENTS, extra: dict[str, str] | None = None) -> Path:
    for name, text in {**FILES, "AGENTS.md": agents, **(extra or {})}.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(text.encode("utf-8"))  # (no newline translation; Python 3.8 too)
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


POM = "<project><groupId>org.bigiron7.labs</groupId><artifactId>demo</artifactId></project>\n"


@pytest.mark.parametrize(
    "words, extra, code",
    [
        ("`org.bigiron7.demo.Prefs`", {}, None),  # the package its code declares
        ("sources in org/bigiron7/demo/ here", {}, None),  # (the package as a path)
        ("`org.bigiron7.demox`", {}, "F6"),  # another word
        ("`org.bigiron7`", {}, "F6"),  # only a part of the package
        ("the `demo-bigiron7-docs` site", {}, "F6"),  # not declared public
        (  # a name that only code holds is not declared
            "the `demo-bigiron7-docs` site\n<!-- check-agents-md: public demo-bigiron7-docs -->",
            {},
            "F6",
        ),
        (  # pom.xml's groupId is declared
            "`org.bigiron7.labs:demo`\n<!-- check-agents-md: public org.bigiron7.labs -->",
            {"pom.xml": POM},
            None,
        ),
        (  # the site's word and one more part, in a tracked file but not declared
            "bigiron7.lab.example\n<!-- check-agents-md: public bigiron7.lab -->",
            {"tools/hosts.txt": "bigiron7.lab\n"},
            "F6",
        ),
        ("bigiron7 and `org.bigiron7.demo`", {}, "F6"),  # the site's name alone stays a finding
        (
            "a bigiron7 host\n<!-- check-agents-md: ignore bigiron7 -->",
            {},
            "F6",  # the ignore comment never exempts a site's name
        ),
    ],
)
def test_site_name_in_a_public_name(tmp_path, capsys, monkeypatch, words, extra, code):
    monkeypatch.setenv("AGENTS_MD_SITE_PATTERN", r"bigiron\d+")
    text = AGENTS.replace("A demo package.", f"A demo package: {words}.")
    rc, codes, out = _run(_project(tmp_path, text, extra), capsys)
    assert codes == ({code} if code else set()), out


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


def test_check_on_another_drive(tmp_path, capsys, monkeypatch):
    # (Windows: os.path.relpath raises ValueError when the check and the repository are on
    # different drives; the check is then not in the repository)
    real = cam.os.path.relpath
    mine = cam.os.path.abspath(cam.__file__)

    def relpath(path, start=None):
        if path == mine:
            raise ValueError("path is on mount 'D:', start on mount 'C:'")
        return real(path, start)

    monkeypatch.setattr(cam.os.path, "relpath", relpath)
    rc, codes, out = _run(_project(tmp_path), capsys)
    assert (rc, codes) == (0, set()), out


@pytest.mark.parametrize(
    "words, extra",
    [
        ("on the bigiron7 host\n<!-- check-agents-md: public bigiron7 -->", {}),
        ("on bigiron7.lab.example\n<!-- check-agents-md: public bigiron7 -->", {}),
        ("on host bigiron7", {"src/bigiron7/__init__.py": ""}),
        ("on host bigiron7", {"src/X.java": "package bigiron7;\n"}),
        ("on host bigiron7.bigiron8", {"src/X.java": "package bigiron7.bigiron8;\n"}),
    ],
)
def test_site_name_is_never_public_alone(tmp_path, capsys, monkeypatch, words, extra):
    # a public name that the site's pattern matches in full (or in each part) allows nothing
    monkeypatch.setenv("AGENTS_MD_SITE_PATTERN", r"bigiron\d+")
    text = AGENTS.replace("A demo package.", f"A demo package {words}.")
    rc, codes, out = _run(_project(tmp_path, text, extra), capsys)
    assert rc == 1 and codes == {"F6"}, out


def test_gitignored_paths(tmp_path, capsys):
    extra = {
        ".gitignore": "/wheelhouse/\n*.so\n!keep.so\nsrc/**/gen_*.py\nlib/\n*.txt\n"
        "out[[:digit:]]/\nbiuld/\n",
        "src/demo/lib/helper.py": "",  # (tracked although lib/ is ignored: force-added)
        "tools/gen_list.txt": "",  # (the same)
    }
    for name, code in [
        ("`wheelhouse/demo-2.1.0.whl`", None),
        ("`src/demo/_ext.so`", None),
        ("`src/demo/sub/gen_x.py`", None),
        ("`out7/run.log`", None),
        ("`src/demo/keep.so`", "R1"),  # (negated)
        ("`src/demo/gen.py`", "R1"),
        ("`src/demo/lib/hepler.py`", "R1"),  # in an ignored folder that holds tracked files
        ("`tools/gen_lst.txt`", "R1"),  # beside a tracked file the rules ignore
        ("`tools/biuld`", "R1"),  # (biuld/ is a folder's pattern)
    ]:
        root = tmp_path / name.strip("`").replace("/", "_")
        text = AGENTS.replace("A demo package.", f"A demo package. Built: {name}.")
        rc, codes, out = _run(_project(root, text, extra), capsys)
        assert codes == ({code} if code else set()), (name, out)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_gitignore_pattern_not_valid(tmp_path, capsys):
    # (Git skips a pattern it cannot read; so does the check, with a note)
    extra = {".gitignore": "[z-a]x/\n"}
    text = AGENTS.replace("A demo package.", "A demo package. See `x/y.py`.")
    rc = cam.main(["--root", str(_project(tmp_path, text, extra))])
    out = capsys.readouterr().out
    assert rc == 1 and "R1: x/y.py" in out and "note: a .gitignore pattern" in out, out


def test_gitignore_nested_set_under_w_error(tmp_path, capsys):
    # ([[]x makes re emit a FutureWarning; with warnings as errors the check must still run)
    import warnings

    extra = {".gitignore": "[[]x\n"}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rc, codes, out = _run(_project(tmp_path, extra=extra), capsys)
    assert (rc, codes) == (0, set()), out


def test_options_of_test_binaries(tmp_path, capsys):
    # a test or benchmark target takes its framework's options (--gtest_filter): not R5
    cmake = FILES["CMakeLists.txt"] + (
        "add_executable(demo_tests tests/test_io.cpp)\n"
        "target_link_libraries(demo_tests GTest::gtest_main)\n"
    )
    text = AGENTS.replace(
        "python tools/gen_list.py --check\n",
        "python tools/gen_list.py --check\n./build/demo_tests --gtest_filter=Io.*\n",
    )
    rc, codes, out = _run(_project(tmp_path, text, {"CMakeLists.txt": cmake}), capsys)
    assert (rc, codes) == (0, set()), out


def test_property_in_the_pom(tmp_path, capsys):
    pom = "<project><properties><demoapp.nativeDir>x</demoapp.nativeDir></properties></project>\n"
    text = AGENTS.replace("`OMP_NUM_THREADS` is not read.", "`-Ddemoapp.nativeDir=<folder>`.")
    rc, codes, out = _run(_project(tmp_path, text, {"pom.xml": pom}), capsys)
    assert (rc, codes) == (0, set()), out


def test_own_path_before_its_first_commit(tmp_path):
    # the check's copy in a Git checkout, not yet committed: its own path is not a finding,
    # another untracked file is
    root = _project(tmp_path)
    (root / "tools").mkdir(exist_ok=True)
    shutil.copy(TOOL, root / "tools" / "check_agents_md.py")
    (root / "tools" / "other.py").write_text("", encoding="utf-8")
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t.invalid"]
    subprocess.run(git + ["init", "-q"], check=True)
    subprocess.run(git + ["add", "-A"], check=True)
    subprocess.run(
        git + ["rm", "-q", "--cached", "tools/check_agents_md.py", "tools/other.py"], check=True
    )

    def run(text: str) -> subprocess.CompletedProcess:
        (root / "AGENTS.md").write_bytes(text.encode("utf-8"))
        cmd = [
            sys.executable,
            str(root / "tools" / "check_agents_md.py"),
            "--root",
            str(root),
            "-q",
        ]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=120)

    r = run(AGENTS.replace("python tools/gen_list.py --check", "python tools/check_agents_md.py"))
    assert r.returncode == 0, r.stdout + r.stderr
    r = run(AGENTS.replace("python tools/gen_list.py --check", "python tools/other.py"))
    assert r.returncode == 1 and "R1: tools/other.py" in r.stdout, r.stdout + r.stderr


def test_own_source_holds_no_private_literal():
    # repositories scan their files for home folders: the check's patterns are split
    src = TOOL.read_text(encoding="utf-8")
    for literal in ("/" + "home/", "/" + "Users/", "\\" + "Users\\"):
        assert literal not in src, literal


def test_runs_on_python_3_8():
    # (the syntax; the check uses no library call newer than 3.8)
    ast.parse(TOOL.read_text(encoding="utf-8"), feature_version=(3, 8))


def test_missing_file(tmp_path, capsys):
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    assert cam.main(["--root", str(tmp_path)]) == 2
