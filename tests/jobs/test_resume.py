"""``petakit5d.jobs.resume``: the id of a call's temporary result and flags (its settings, input
and small files), the start that two processes share, and what is said and left alone."""

from __future__ import annotations

import ast
import inspect
import json
import os
import threading
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

from petakit5d.core.paths import slash_path
from petakit5d.jobs import resume as R

SIZE, DTYPE = (4, 5, 6), "uint16"

# every function that keeps flags or a temporary result under an id of ``Resumable``, and the
# parameters it leaves out of it beside ``RESOURCES`` (each: why it changes no voxel is in its code)
USERS = {
    "petakit5d.decon.large.decon_large_in_place": set(),
    "petakit5d.deskew_rotate.zarr.deskew_rotate_zarr": {"gpu_job", "task_size"},
    "petakit5d.io.bioformats.bioformats_to_tiff_or_zarr_dataset": set(),
    "petakit5d.io.n5.n5_to_zarr": set(),
    "petakit5d.io.n5.zarr_to_n5": set(),
    "petakit5d.io.resave.resave_zarr": set(),
    "petakit5d.stitch.volume.stitch_volume": {
        "local_worker_num", "local_worker_num_tiles", "max_file_num_per_folder", "max_trial_num",
        "mip_axis", "save_mip", "save_processed_tiles", "unit_wait_time",
    },
    "petakit5d.tools.crop.crop_zarr": set(),
    "petakit5d.tools.mip._mip_zarr_files": {"block_flag_fullpaths"},
    "petakit5d.tools.puncta_removal.puncta_removal_zarr": set(),
    "petakit5d.tools.resample.resample_zarr": set(),
    "petakit5d.tools.unmix.unmix_channels_zarr": set(),
}  # fmt: skip


def _call(values=None, uuid="u1", **kw):
    kw.setdefault("inputs", [("/d/in.zarr", SIZE, DTYPE)])
    return R.Resumable(uuid, "f", {"a": 1, "b": (2, 3)} if values is None else values, **kw)


def _node(name):
    module, _, func = name.rpartition(".")
    m = import_module(module)
    tree = ast.parse(Path(m.__file__).read_text(encoding="utf-8"))
    (node,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == func]
    return getattr(m, func), node


@pytest.mark.parametrize("name", USERS)
def test_every_parameter_counts_or_is_named(name):
    """the function's parameters are taken all at once, before anything changes them, and those
    left out are the ones of the list above"""
    func, node = _node(name)
    (call,) = [
        n for n in ast.walk(node)
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "Resumable"
    ]  # fmt: skip
    given = call.args[2].id
    ignore = {
        c.value for k in call.keywords if k.arg == "ignore"
        for c in ast.walk(k.value) if isinstance(c, ast.Constant)
    }  # fmt: skip
    assert ignore == USERS[name] and ignore <= set(inspect.signature(func).parameters)
    # the statements before the parameters are taken: the docstring, and the decon's method
    before = []
    for s in node.body:
        if isinstance(s, ast.Assign) and getattr(s.targets[0], "id", "") == given:
            assert ast.unparse(s.value) == "dict(locals())"
            break
        before.append(s)
    assert len(before) <= 2
    assert all("resolve_method" in ast.unparse(s) for s in before[1:])


def test_the_users_are_all_listed():
    src = Path(R.__file__).parents[1]
    found = set()
    for p in src.rglob("*.py"):
        for n in ast.parse(p.read_text(encoding="utf-8")).body:
            if isinstance(n, ast.FunctionDef) and any(
                isinstance(c, ast.Call) and getattr(c.func, "id", "") == "Resumable"
                for c in ast.walk(n)
            ):
                mod = ".".join(p.relative_to(src).with_suffix("").parts)
                found.add(f"petakit5d.{mod}.{n.name}")
    assert found == set(USERS)


def test_equal_settings_give_the_same_id(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a = {"size": (1, 2), "x": 2, "m": None, "big": np.arange(5000)}
    b = {"big": np.arange(5000), "x": 2.0, "size": np.array([1.0, 2.0]), "m": None}
    assert _call(a).id == _call(b).id == f"u1_{_call(a).digest}" and len(_call(a).digest) == 8
    # what a retry may change
    more = {"cpus_per_task": 8, "uuid": "z", "job_log_dir": "/l", "parse_cluster": False}
    assert _call({**a, **more}).id == _call(a).id
    assert _call({**a, "gpu_job": 1}, ignore=["gpu_job"]).id == _call(a).id
    # (the input by a relative path)
    rel = _call(inputs=[("in.zarr", SIZE, DTYPE)])
    assert rel.id == _call(inputs=[(f"{tmp_path}/in.zarr", SIZE, DTYPE)]).id
    assert _call({"p": "/d//psfs/"}).id == _call({"p": "/d/psfs"}).id
    # (Windows' rule from Python 3.13 on: a path without a drive is not absolute)
    with monkeypatch.context() as m:
        m.setattr(os.path, "isabs", lambda p: p[1:3] == ":/" or p[:2] == "//")
        same = [_call({"p": p}).id for p in ("/d//psfs/", "/d/psfs", "C:/d//psfs/", "C:/d/psfs")]
    assert same[0] == same[1] and same[2] == same[3] and same[1] != same[2]
    assert _call(uuid="u2").digest == _call().digest


def test_everything_else_changes_the_id(tmp_path, monkeypatch):
    f = tmp_path / "psf.tif"
    f.write_bytes(b"1")
    folder = tmp_path / "bg.zarr"
    folder.mkdir()
    (folder / "0").write_bytes(b"1")
    base = {"a": 1, "b": (2, 3)}

    def ids():
        yield _call().id
        yield _call({**base, "a": 1.5}).id
        yield _call({**base, "a": "1"}).id
        yield _call({**base, "a": True}).id
        yield _call({**base, "a": None}).id
        yield _call({**base, "b": (3, 2)}).id
        yield _call({**base, "new_option": 1}).id
        yield _call(inputs=[("/d/in2.zarr", SIZE, DTYPE)]).id
        yield _call(inputs=[("/d/in.zarr", (4, 5, 7), DTYPE)]).id
        yield _call(inputs=[("/d/in.zarr", SIZE, "single")]).id
        yield _call(extra={"shift": np.zeros(3)}).id
        yield _call(extra={"shift": np.ones(3)}).id
        for p in (f, folder):
            yield _call(files=[p]).id
        # (big arrays by their contents; what can't be described is never the same)
        for a in (np.zeros(5000), np.ones(5000), np.zeros((50, 100)), np.zeros(5000, np.float32)):
            yield _call({"a": a}).id
        yield _call({"a": print}).id
        yield _call({"a": print}).id

    first = list(ids())
    assert len(set(first)) == len(first)
    f.write_bytes(b"2")
    (folder / "0").write_bytes(b"2")
    changed = [_call(files=[p]).id for p in (f, folder)]
    assert not set(changed) & set(first)
    # another input under the same path
    (tmp_path / "in.zarr").mkdir()
    for meta in (tmp_path / "in.zarr" / ".zarray", tmp_path / "in.tif"):
        meta.touch()
        fn = str(tmp_path / meta.relative_to(tmp_path).parts[0])
        os.utime(meta, ns=(1, 1))
        old = _call(inputs=[(fn, SIZE, DTYPE)]).id
        assert _call(inputs=[(fn, SIZE, DTYPE)]).id == old
        os.utime(meta, ns=(1, 2000))
        assert _call(inputs=[(fn, SIZE, DTYPE)]).id != old
    # another version's blocks are not mixed in
    import petakit5d

    monkeypatch.setattr(petakit5d, "__version__", "0.0.1")
    assert _call().id != first[0]


def _start(call, root, name="r.zarr", create=os.mkdir):
    tmp, flags = f"{root}/{name}_{call.id}", f"{root}/zarr_flag/{name}_{call.id}/"
    return call.start(tmp, flags, create), Path(tmp), Path(flags)


def test_start_makes_it_once_and_says_what_it_leaves(tmp_path, capsys):
    call = _call()
    made, tmp, flags = _start(call, tmp_path)
    assert made and tmp.is_dir() and capsys.readouterr().out == ""
    assert json.loads((flags / R.SETTINGS_NAME).read_text())["parameters"] == {"a": 1, "b": [2, 3]}
    (flags / "blocks_1_5.mat").touch()
    # again: kept, with its flags
    assert not _start(call, tmp_path)[0] and (flags / "blocks_1_5.mat").exists()
    # other settings: beside it, one line
    made, tmp2, flags2 = _start(_call({"a": 2}), tmp_path)
    out = capsys.readouterr().out
    assert made and tmp2 != tmp and not list(flags2.glob("*.mat"))
    assert (flags / "blocks_1_5.mat").exists() and tmp.is_dir()
    assert out.count("\n") == 1 and flags.name in out and "started anew" in out
    # another file, and another uuid, say nothing
    assert _start(call, tmp_path, "other.zarr")[0] and _start(_call(uuid="u12"), tmp_path)[0]
    assert capsys.readouterr().out == ""


def test_an_older_versions_work_is_named_and_left(tmp_path, capsys):
    """1.0.0rc3 and earlier named the folders after the uuid alone, and recorded no settings"""
    old = tmp_path / "zarr_flag" / "r.zarr_u1"
    old.mkdir(parents=True)
    (old / "blocks_1_5.mat").touch()
    (tmp_path / "r.zarr_u1").mkdir()
    made, _, flags = _start(_call(), tmp_path)
    assert made and not list(flags.glob("*.mat"))
    assert (old / "blocks_1_5.mat").exists() and (tmp_path / "r.zarr_u1").is_dir()
    assert f"({slash_path(old)} and" in slash_path(capsys.readouterr().out)


def test_flags_without_a_result_are_removed(tmp_path):
    call = _call()
    _, tmp, flags = _start(call, tmp_path)
    tmp.rmdir()
    (flags / "tasks_1_2").mkdir()
    for f in ("blocks_1_5.mat", "tasks_1_2/blocks_1_2.mat", "writer.txt"):
        (flags / f).touch()
    assert _start(call, tmp_path)[0]
    assert sorted(p.name for p in flags.rglob("*")) == [R.SETTINGS_NAME, "tasks_1_2", "writer.txt"]


def test_two_processes_make_it_once(tmp_path):
    """each makes its own under a private name; one is put in place, neither is emptied"""
    call, both = _call(), threading.Barrier(2)
    made = []

    def create(path):
        os.mkdir(path)
        Path(path, path[-8:]).touch()
        both.wait(30)  # (neither saw a result)

    def one():
        made.append(_start(call, tmp_path, create=create)[0])

    ts = [threading.Thread(target=one) for _ in range(2)]
    [t.start() for t in ts]
    [t.join(60) for t in ts]
    assert sorted(made) == [False, True]
    (res,) = tmp_path.glob("r.zarr*")
    assert res.name == f"r.zarr_{call.id}" and len(list(res.iterdir())) == 1


def test_a_failed_start_leaves_nothing(tmp_path):
    def create(path):
        os.mkdir(path)
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        _start(_call(), tmp_path, create=create)
    assert not list(tmp_path.glob("r.zarr*"))


def test_an_input_that_is_gone(tmp_path, monkeypatch):
    (tmp_path / "in").mkdir()
    flag = tmp_path / "a.mat"
    flag.touch()
    call, res = _call(), str(tmp_path / "res.zarr")
    gone, there = str(tmp_path / "gone"), str(tmp_path / "in")
    call.refuse_missing([there, gone], [str(tmp_path / "b.mat"), str(flag)], res)
    with pytest.raises(R.ResumeError, match="Nothing is published") as e:
        call.refuse_missing([there, gone], [str(flag), str(tmp_path / "b.mat")], res)
    assert e.value.identifier == "petakit5d:jobs:inputRemoved"
    # (one that is there again, after its task was given up)
    from petakit5d.jobs import framework

    # (run_tasks has every path with '/')
    monkeypatch.setattr(framework, "inputs_given_up", {slash_path(there)})
    with pytest.raises(R.ResumeError, match="Nothing is published"):
        call.refuse_missing([there], [str(tmp_path / "b.mat")], res)
    call.refuse_missing([there], [str(flag)], res)
    os.mkdir(res)  # (another writer's result is kept, and its flags are removed)
    call.refuse_missing([there, gone], [str(flag), str(tmp_path / "b.mat")], res)


def test_a_temporary_of_a_whole_file(tmp_path):
    for name in ("a_u1.zarr", "a.zarr_u1"):
        p = str(tmp_path / name)
        q, r = R.whole_temporary(p), R.whole_temporary(p)
        assert q != r and q.startswith(p + "_") and not q.endswith(".zarr")
        assert os.listdir(tmp_path) == []
