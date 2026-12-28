"""``decon_dataset`` with ``gpu_job`` and without jobs: files with the same settings and size go on
in one ``decon_file`` call, which reads each during the decon of the one before. Every file is
still its own: an error leaves the others as they are, and another process may take files meanwhile.

No GPU is needed: the decon runs on the CPU where the files ask for the GPU, which has room."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pytest

from petakit5d.decon import dataset as D
from petakit5d.decon import file as FR
from petakit5d.decon import rl_file as F
from petakit5d.io import read_tiff
from petakit5d.testing.synth import CounterRNG, beads, decon_psf, write_tiff

SIZE = (24, 32, 28)  # (z, y, x)


def name(t: int, cam: str = "A") -> str:
    return (
        f"Scan_Iter_0000_0000_Cam{cam}_ch0_CAM1_stack0000_488nm_0000000msec_0000000000msecAbs_"
        f"000x_000y_000z_{t:04d}t"
    )


def make_data(root: Path, n: int, cams: str = "A", sizes=None) -> Path:
    data = root / "data"
    data.mkdir(parents=True)
    for t in range(n):
        size = (sizes or {}).get(t, SIZE)
        for c, cam in enumerate(cams):
            pos = CounterRNG(10 * c + t, "local_gpu").uniform((5, 3)) * (np.array(size) - 6) + 3
            im = np.floor(beads(size, pos, (1.5, 1.5), 1000.0, 100.0)).astype(np.uint16)
            write_tiff(str(data / f"{name(t, cam)}.tif"), im)
    psf = np.floor(decon_psf((15, 15, 15), (1.5, 1.2)) + np.float32(0.5)).astype(np.uint16)
    for cam in cams:
        write_tiff(str(root / f"PSF_{cam}.tif"), psf)
    return data


def decon(root: Path, cams: str = "A", **kw) -> None:
    args = {
        "channel_patterns": [f"Cam{c}_ch0" for c in cams],
        "psf_fullpaths": [str(root / f"PSF_{c}.tif") for c in cams],
        "xy_pixel_size": 0.108, "dz": 0.2, "dz_psf": 0.2, "parse_cluster": False,
        "gpu_job": True,
    }  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        D.decon_dataset([str(root / "data") + "/"], **{**args, **kw})


class Spy:
    """the files of each ``decon_file`` call, the files read ahead, and what a file's decon does"""

    def __init__(self, monkeypatch) -> None:
        self.calls: list[list[str]] = []
        self.ahead: list[str] = []
        self.at: dict[str, object] = {}
        file, frame, read = FR.decon_file, F.rl_decon_file, FR.read_frame

        def decon_file(*args, **kw):
            self.calls.append([])
            return file(*args, **kw)

        def rl_decon_file(fn, *args, **kw):
            stem = os.path.basename(fn)[:-4]
            self.calls[-1].append(stem)
            assert kw["use_gpu"]
            kw["use_gpu"] = False
            if stem in self.at:
                self.at[stem]()
            return frame(fn, *args, **kw)

        def read_frame(fn, gpu=False):
            self.ahead.append(os.path.basename(fn)[:-4])
            return read(fn)

        monkeypatch.setattr(FR, "decon_file", decon_file)
        monkeypatch.setattr(F, "rl_decon_file", rl_decon_file)
        monkeypatch.setattr(FR, "read_frame", read_frame)
        monkeypatch.setattr(FR, "gpu_free_bytes", lambda: 10**15)


@pytest.fixture
def spy(monkeypatch):
    return Spy(monkeypatch)


def same_results(root: Path, names, folder: str = "matlab_decon", want: str = "single") -> None:
    for x in names:
        a, b = (read_tiff(str(root / "data" / d / f"{x}.tif")) for d in (folder, want))
        assert a.dtype == b.dtype and np.array_equal(a, b)
    assert not list((root / "data" / folder).glob("*.tmp"))


def one_by_one(root: Path, spy: Spy, monkeypatch, **kw) -> None:
    """the results of a call per file (no room to read ahead), in data/single"""
    with monkeypatch.context() as m:
        m.setattr(FR, "gpu_free_bytes", lambda: 0)
        decon(root, result_dir_name="single", **kw)
    assert all(len(c) == 1 for c in spy.calls) and not spy.ahead
    spy.calls.clear()


def test_files_go_on_in_one_call(tmp_path, spy, monkeypatch):
    make_data(tmp_path, 10)
    one_by_one(tmp_path, spy, monkeypatch)
    decon(tmp_path)
    names = [name(t) for t in range(10)]
    # (at most 8 a call; every one but a call's first is read ahead)
    assert spy.calls == [names[:8], names[8:]]
    assert spy.ahead == names[1:8] + names[9:]
    same_results(tmp_path, names)


def test_files_with_other_settings_or_sizes_are_in_other_calls(tmp_path, spy, monkeypatch):
    make_data(tmp_path, 3, "AB", sizes={1: (24, 28, 32)})
    kw = {"cams": "AB", "background": [100, 90]}
    one_by_one(tmp_path, spy, monkeypatch, **kw)
    decon(tmp_path, **kw)
    assert sorted(map(sorted, spy.calls)) == sorted(
        [[name(0, c), name(2, c)] for c in "AB"] + [[name(1, c)] for c in "AB"]
    )
    same_results(tmp_path, [name(t, c) for t in range(3) for c in "AB"])


def test_the_file_that_makes_the_mask_is_done_first(tmp_path, spy, monkeypatch):
    make_data(tmp_path, 4)
    kw = {"edge_erosion": 2, "erode_by_ftp": True}
    one_by_one(tmp_path, spy, monkeypatch, **kw)
    decon(tmp_path, **kw)
    names = [name(t) for t in range(4)]
    assert spy.calls == [names[:1], names[1:]]
    same_results(tmp_path, names)


def test_an_error_leaves_the_other_files_alone(tmp_path, spy, monkeypatch):
    make_data(tmp_path, 4)
    one_by_one(tmp_path, spy, monkeypatch)

    def fail():
        raise RuntimeError("on purpose")

    spy.at[name(1)] = fail
    with pytest.raises(RuntimeError, match="on purpose"):
        decon(tmp_path)
    out = tmp_path / "data" / "matlab_decon"
    # the file before is made; the next one, which was already taken, is free again
    assert [p.name for p in out.glob("Scan*.tif")] == [f"{name(0)}.tif"]
    assert [p.name for p in out.glob("*.tmp")] == [f"{name(1)}.tmp"]
    spy.at.clear()
    os.remove(out / f"{name(1)}.tmp")
    decon(tmp_path)
    same_results(tmp_path, [name(t) for t in range(4)])


def test_a_next_file_that_can_t_be_read_fails_alone(tmp_path, spy, monkeypatch):
    data = make_data(tmp_path, 3)
    (data / f"{name(1)}.tif").write_bytes(b"no tiff")
    with pytest.raises(Exception, match="."):
        decon(tmp_path)
    assert (data / "matlab_decon" / f"{name(0)}.tif").is_file()
    # (0 and 2 went on in one call, before it)
    assert spy.calls[0] == [name(0), name(2)]


def test_another_process_gets_its_share(tmp_path, spy, monkeypatch):
    """only the file that runs and the next one are taken: one that another process starts or
    finishes meanwhile is left to it"""
    make_data(tmp_path, 5)
    one_by_one(tmp_path, spy, monkeypatch)
    out = tmp_path / "data" / "matlab_decon"
    taken: list[list[str]] = []

    def other():
        left = [p for p in out.glob("*.tmp") if not p.with_suffix(".tif").exists()]
        taken.append(sorted(p.name[-6:-5] for p in left))
        result = read_tiff(str(tmp_path / "data" / "single" / f"{name(3)}.tif"))
        write_tiff(str(out / f"{name(3)}.tif"), result)

    spy.at[name(1)] = other
    decon(tmp_path)
    assert taken == [["1", "2"]]
    assert spy.calls == [[name(0), name(1), name(2), name(4)]]
    same_results(tmp_path, [name(t) for t in range(5)])


def test_a_file_with_a_young_marker_is_waited_for(tmp_path, spy, monkeypatch):
    make_data(tmp_path, 3)
    one_by_one(tmp_path, spy, monkeypatch)
    out = tmp_path / "data" / "matlab_decon"
    out.mkdir()
    (out / f"{name(1)}.tmp").write_text("")
    # (the round's wait: the other process ends without a result, and its marker is old)
    from petakit5d.jobs import files

    monkeypatch.setattr(files, "wait_for_files", lambda *a: os.utime(
        out / f"{name(1)}.tmp", (1, 1)))  # fmt: skip
    decon(tmp_path)
    assert spy.calls == [[name(0), name(2)], [name(1)]]
    same_results(tmp_path, [name(t) for t in range(3)])


@pytest.mark.parametrize("way", ["together", "alone", "in blocks"])
def test_without_a_gpu_no_marker_is_left(tmp_path, spy, monkeypatch, way):
    """the next call would wait for it. Of files that go on together, of one that makes the mask of
    the others, and of a large file; a marker that another process holds stays"""
    import petakit5d.decon
    from petakit5d.gpu.device import NoUsableGPUError

    make_data(tmp_path, 3)
    out = tmp_path / "data" / "matlab_decon"
    out.mkdir()
    (out / f"{name(1)}.tmp").write_text("")
    there = []

    def none(*args, **kw):
        there.append(sorted(p.name for p in out.glob("*.tmp")))
        raise NoUsableGPUError("none here")

    spy.at[name(0)] = none
    kw = {}
    if way == "alone":
        kw = {"edge_erosion": 2, "erode_by_ftp": True}
    if way == "in blocks":
        kw = {"large_file": True, "large_method": "inmemory"}
        monkeypatch.setattr(petakit5d.decon, "decon_large_in_memory", none)
    with pytest.raises(NoUsableGPUError, match="none here"):
        decon(tmp_path, **kw)
    # (its own, and that of the third file where it is read ahead already)
    assert len(there) == 1 and f"{name(0)}.tmp" in there[0]
    assert [p.name for p in out.glob("*.tmp")] == [f"{name(1)}.tmp"]


def test_after_another_error_the_marker_stays(tmp_path, spy):
    make_data(tmp_path, 2)

    def broken():
        raise RuntimeError("damaged")

    spy.at[name(0)] = broken
    with pytest.raises(RuntimeError, match="damaged"):
        decon(tmp_path)
    assert [p.name for p in (tmp_path / "data" / "matlab_decon").glob("*.tmp")] == [
        f"{name(0)}.tmp"
    ]


def test_without_a_gpu_the_marker_of_another_process_stays(tmp_path, spy):
    """(parity row DC13) the call's own marker, taken over by another process since"""
    from petakit5d.gpu.device import NoUsableGPUError

    make_data(tmp_path, 1)
    marker = tmp_path / "data" / "matlab_decon" / f"{name(0)}.tmp"

    def none():
        st = marker.stat()
        os.utime(marker, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))
        raise NoUsableGPUError("none here")

    spy.at[name(0)] = none
    with pytest.raises(NoUsableGPUError, match="none here"):
        decon(tmp_path)
    assert marker.is_file()


def test_without_a_gpu_a_marker_that_cant_go_hides_no_error(tmp_path, spy, monkeypatch):
    from petakit5d.gpu.device import NoUsableGPUError

    make_data(tmp_path, 1)
    remove, asked = os.remove, []

    def held(path, *args, **kw):
        if str(path).endswith(".tmp"):
            asked.append(path)
            raise PermissionError(13, "open in another process", str(path))
        return remove(path, *args, **kw)

    def none():
        monkeypatch.setattr(os, "remove", held)
        raise NoUsableGPUError("none here")

    spy.at[name(0)] = none
    with pytest.raises(NoUsableGPUError, match="none here"):
        decon(tmp_path)
    assert len(asked) == 1


def test_of_two_that_look_at_once_one_gets_the_file(tmp_path, monkeypatch):
    """(parity row DC13) the other one leaves the marker as it is"""
    from petakit5d.jobs import files

    c = {"tmp_marker": str(tmp_path / "a.tmp")}
    other = dict(c)
    # (a look before the first one's marker was there)
    monkeypatch.setattr(os.path, "exists", lambda p: False)
    assert D._mark(c, 1.0) and D._ours(c)
    before = os.stat(c["tmp_marker"]).st_mtime_ns
    assert not D._mark(other, 1.0)
    assert os.stat(c["tmp_marker"]).st_mtime_ns == before and D._ours(c)
    monkeypatch.undo()
    # (the first one is done, and removes its marker while the other looks at its age)
    with monkeypatch.context() as m:

        def gone(path, limit):
            raise FileNotFoundError(path)

        m.setattr(files, "marker_age_minutes", gone)
        assert not D._mark(other, 1.0)
    # (an old one is taken over: the first process doesn't remove it any more)
    os.utime(c["tmp_marker"], (1, 1))
    D._keep_time(c)
    assert D._mark(other, 1.0) and D._ours(other) and not D._ours(c)
    D._unmark(c)
    assert os.path.exists(c["tmp_marker"])
    D._unmark(other)
    assert not os.path.exists(c["tmp_marker"])


@pytest.mark.parametrize("taken_over", [False, True])
def test_the_marker_of_a_file_read_ahead(tmp_path, taken_over):
    """(parity row DC13) its age counts from the file's start; one that another process has taken
    over since stays that process's"""
    files = [{"tmp_marker": str(tmp_path / f"{n}.tmp"), "frame": n, "key": 0} for n in "ab"]
    assert D._mark(files[0], 1.0)
    run = D._NextFiles(files[0], [files[1]], lambda c: D._mark(c, 1.0))
    run.starts("a")
    assert run.next() == "b" and run.taken == files
    marker = files[1]["tmp_marker"]
    os.utime(marker, (1000, 1000))
    if not taken_over:
        D._keep_time(files[1])
    run.starts("b")
    assert (os.stat(marker).st_mtime == 1000) is taken_over
    assert D._ours(files[1]) is not taken_over
