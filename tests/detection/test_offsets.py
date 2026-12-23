"""Channel offsets in x and z (the lab's XR_correctXZoffsetData3D and XZoffsetEstimation3D):
oracle cases on synthetic deskewed frames, and unit tests of the port's rules (task C04a)."""

import os
import re
from pathlib import Path

import numpy as np
import pytest

from petakit5d.core.arrays import to_matlab
from petakit5d.detection import condition as cond
from petakit5d.detection import offsets
from petakit5d.testing import oracle, synth
from petakit5d.testing.cases import Case, In, InPath, Tree, Value, Vol, mcell
from petakit5d.testing.compare import Masks, tol
from petakit5d.testing.compare import tree as tree_spec

DS_SIZE = (14, 10, 36)  # (z, y, x)
# xz_offset.mat holds the channels' folders, which the port makes with MATLAB's filesep
# ('\\' on Windows, as MATLAB there); the references were made on Linux: the files' texts are
# compared with '/' for every separator
SLASHES = ((r"\\", "/"),)
SPOTS = (
    (4.2, 3.1, 9.4), (7.6, 6.2, 14.8), (10.1, 2.7, 21.3), (5.5, 7.4, 26.6), (8.8, 4.9, 18.2),
    (11.4, 6.6, 12.1), (3.7, 5.3, 29.5),
)  # fmt: skip
W1 = "detection.md W1"


def ds_volume(shift=(0, 0, 0), stream="ch1", amp=300.0, size=DS_SIZE) -> np.ndarray:
    """a deskewed-like frame (z, y, x), single: spots shifted by (z, y, x) voxels on a noisy
    background, zero outside the deskewed parallelogram"""
    pos = np.array(SPOTS, dtype=np.float64) + np.array(shift, dtype=np.float64)
    vol = synth.beads(size, pos, (1.4, 1.2), np.full(len(SPOTS), amp), 100.0)
    noise = synth.CounterRNG(2026, f"offsets/{stream}").normal(size)
    v = vol + 3.0 * noise
    nz, _, nx = size
    z = np.arange(nz)[:, None, None]
    x = np.arange(nx)[None, None, :]
    inside = (x >= z) & (x <= nx - 1 - (nz - 1 - z))
    return np.where(inside, v, 0.0).astype(np.float32)


CHANNELS = {"ch1": (0, 0, 0), "ch2": (-1, 0, 2), "ch3": (1, 0, -3)}


def _bump(peaks, size=(15, 11)) -> np.ndarray:
    """a 15 x 11 matrix (x shifts, z shifts) with exact values: 1 - distance^2 / 64 to the
    nearest of the given (row, column) peaks, each peak lifted by its height"""
    i, j = np.meshgrid(np.arange(size[0]), np.arange(size[1]), indexing="ij")
    m = np.full(size, -1.0)
    for (r, c), h in peaks:
        m = np.maximum(m, h - ((i - r) ** 2 + (j - c) ** 2) / 64)
    return m


PICKS = {
    "one": _bump([((9, 3), 1.0)]),
    "tie_in_x": _bump([((6, 5), 1.0), ((8, 5), 1.0)]),
    "tie_in_z": _bump([((7, 4), 1.0), ((7, 6), 1.0)]),
    "four_equal": _bump([((6, 4), 1.0), ((8, 4), 1.0), ((6, 6), 1.0), ((8, 6), 1.0)]),
    "nearer_lower": _bump([((3, 2), 1.0), ((8, 6), 0.5)]),
    "border_peak": _bump([((0, 5), 1.0), ((10, 8), 0.4)]),
    "only_border": _bump([((14, 0), 1.0)]),
    "plateau": np.where(_bump([((7, 5), 1.0)]) > 0.95, 1.0, _bump([((7, 5), 1.0)])),
    "flat": np.full((15, 11), 0.25),
    "far_corner_interior": _bump([((13, 9), 1.0), ((1, 1), 1.0)]),
    # one maximum of two diagonal pixels: equally near MATLAB's middle, not (8, 6)'s
    "diagonal_pair": _bump([((6, 4), 1.0), ((7, 5), 1.0)]),
    # equally near the middle: the first in column-major order, not in row-major order
    "antidiagonal_pair": _bump([((6, 5), 1.0), ((7, 4), 1.0)]),
    # maxima on each of the four sides only: none counts
    "border_sides": _bump([((0, 5), 1.0), ((14, 5), 1.0), ((7, 0), 1.0), ((7, 10), 1.0)]),
}


def write_condition(root: Path, chs, n_frames: int, shifts=None, names=None) -> None:
    shifts = shifts or CHANNELS
    movie = root / "Ex1_syn_z0p5"
    for ch in chs:
        for d in (movie / ch, movie / ch / "DS"):
            d.mkdir(parents=True, exist_ok=True)
        for k in range(n_frames):
            name = (names or {}).get(ch, "syn") + f"_stack{k:04d}_{2000 * k:07d}msec.tif"
            s = shifts[ch]  # one shift, or one per frame
            v = ds_volume(s[k] if isinstance(s, list) else s, f"{ch}/{k}")
            synth.write_tiff(movie / ch / name, v)
            synth.write_tiff(movie / ch / "DS" / name, v)


def make_tree(folder) -> None:
    r = Path(folder)
    write_condition(r / "two", ["ch1", "ch2"], 3)
    write_condition(r / "same", ["ch1", "ch2"], 3, shifts={"ch1": (0, 0, 0), "ch2": (0, 0, 0)})
    write_condition(r / "three", ["ch1", "ch2", "ch3"], 3)
    write_condition(r / "twoframes", ["ch1", "ch2"], 2)
    write_condition(r / "five", ["ch1", "ch2"], 5)
    write_condition(r / "oneframe3", ["ch1", "ch2", "ch3"], 1)
    write_condition(r / "flag", ["ch1", "ch2"], 3)
    synth.write_tiff(r / "flag" / "Ex1_syn_z0p5" / "ch1" / "DS" / "keep.tif", ds_volume())
    open(r / "flag" / "Ex1_syn_z0p5" / "ch1" / "DS" / "xz_offset.mat", "w").close()
    write_condition(r / "lock", ["ch1", "ch2"], 3)
    open(r / "lock" / "Ex1_syn_z0p5" / "ch1" / "DS" / "xz_offset.tmp", "w").close()
    write_condition(r / "tiff", ["ch1", "ch2"], 3)
    for ch in ("ch1", "ch2"):
        d = r / "tiff" / "Ex1_syn_z0p5" / ch
        for p in sorted(d.glob("*.tif")) + sorted((d / "DS").glob("*.tif")):
            p.rename(p.with_suffix(".tiff"))


def make_halves(folder) -> None:
    """two frames whose shifts differ by one voxel in x and z: medians of x.5, of both signs"""
    shifts = {
        "ch1": (0, 0, 0),
        "ch2": [(-1, 0, 2), (-2, 0, 3)],
        "ch3": [(1, 0, -2), (2, 0, -3)],
    }
    write_condition(Path(folder) / "halves", ["ch1", "ch2", "ch3"], 2, shifts=shifts)


def make_one(folder) -> None:
    write_condition(Path(folder) / "one", ["ch1"], 1)


CORRECT = (
    "d = XR_loadConditionData3D([in{1} in{2}], in{3}, in{4}); "
    "XR_correctXZoffsetData3D(d, in{5}{:}); out = {};"
)
MARKERS = ("gfp", "rfp", "mcherry")


def _correct(root, rel, chs, mks, opts):
    names = {"Overwrite": "overwrite", "DS": "ds", "sCMOSCameraFlip": "s_cmos_camera_flip"}
    kw = {names[opts[i]]: opts[i + 1] for i in range(0, len(opts), 2)}
    d = cond.load_condition_data(root + rel, list(chs), list(mks))
    offsets.correct_xz_offset_data(d, **kw)


def _cases():
    tree = {"t": Tree(make_tree, "t")}
    cs = []

    def add(cid, rel, chs=("ch1", "ch2"), opts=(), error=None, ignore=()):
        kw = {}
        if error:
            kw = {"expect_error": error, "py_error": (offsets.OffsetError, cond.ConditionError)}
        cs.append(
            Case(
                f"correct.{cid}",
                code=CORRECT,
                args=[InPath("t"), rel, mcell(*chs), mcell(*MARKERS[: len(chs)]), mcell(*opts)],
                py_args=[InPath("t"), rel, list(chs), list(MARKERS[: len(chs)]), list(opts)],
                python=_correct,
                nargout=0,
                inputs=tree,
                tree=tree_spec(masks=SLASHES, ignore=ignore),
                **kw,
            )
        )

    add("two_channels", "two/Ex1_syn_z0p5/")
    add("no_offset", "same/Ex1_syn_z0p5/")
    add("three_channels", "three/Ex1_syn_z0p5/", ("ch1", "ch2", "ch3"))
    add("two_frames", "twoframes/Ex1_syn_z0p5/")
    add("five_frames", "five/Ex1_syn_z0p5/")
    add("unsorted_channels", "two/Ex1_syn_z0p5/", ("ch2", "ch1"))
    add("flag_skips", "flag/Ex1_syn_z0p5/")
    add("flag_overwrite", "flag/Ex1_syn_z0p5/", opts=("Overwrite", True))
    add("lock_skips", "lock/Ex1_syn_z0p5/")
    add("raw_frames", "two/Ex1_syn_z0p5/", opts=("DS", False))
    # frames that are all .tiff: MATLAB's 3D loader fails (measured)
    add("tiff_names", "tiff/Ex1_syn_z0p5/", error="MATLAB:badsubscript")
    # medians of two frames of x.5 and -x.5 (fix, not floor): its own tree
    cs.append(
        Case(
            "correct.two_frames_half_medians",
            code=CORRECT,
            args=[InPath("h"), "halves/Ex1_syn_z0p5/", mcell("ch1", "ch2", "ch3"),
                  mcell(*MARKERS), mcell()],
            py_args=[InPath("h"), "halves/Ex1_syn_z0p5/", ["ch1", "ch2", "ch3"], list(MARKERS), []],
            python=_correct,
            nargout=0,
            inputs={"h": Tree(make_halves, "h")},
            tree=tree_spec(masks=SLASHES),
        )
    )  # fmt: skip
    # MATLAB's error leaves its lock xz_offset.tmp; the port removes the lock it made (parity
    # W21, approved 2026-12-02): not compared. (The error comes at the first channel, before any
    # padding: the port leaves no marker; the pattern only guards against one.)
    add("one_frame_three_channels", "oneframe3/Ex1_syn_z0p5/", ("ch1", "ch2", "ch3"),
        error="MATLAB:badsubscript",
        ignore=(r"oneframe3/.*/xz_offset(\.tmp|_failed\.txt)$",))  # fmt: skip
    # one channel of one frame: the median of no offsets is NaN, which MATLAB's min and max
    # leave out (channel 1 padded by 0, the flag written; Y05): its own tree
    cs.append(
        Case(
            "correct.one_channel_one_frame",
            code=CORRECT,
            args=[InPath("o"), "one/Ex1_syn_z0p5/", mcell("ch1"), mcell("gfp"), mcell()],
            py_args=[InPath("o"), "one/Ex1_syn_z0p5/", ["ch1"], ["gfp"], []],
            python=_correct,
            nargout=0,
            inputs={"o": Tree(make_one, "o")},
            tree=tree_spec(masks=SLASHES),
        )
    )
    # XZoffsetEstimation3D on volumes in memory (MATLAB's (y, x, z), NaN for no data)
    pairs = {
        "shift": (ds_volume(), ds_volume((-1, 0, 2), "b")),
        "same": (ds_volume(), ds_volume((0, 0, 0), "b")),
        "far": (ds_volume(), ds_volume((3, 0, -5), "b")),
    }
    for name, (a, b) in pairs.items():

        def mk(v):
            m = to_matlab(v.astype(np.float64))
            m[m == 0] = np.nan
            return m

        inputs = {"a": Value(lambda a=a: mk(a)), "b": Value(lambda b=b: mk(b))}
        cs.append(
            Case(
                f"estimate.{name}",
                matlab="XZoffsetEstimation3D",
                args=[Vol(In("a")), Vol(In("b"))],
                python=offsets.xz_offset_estimation_3d,
                py_out=lambda r: [float(r[0]), float(r[1])],
                nargout=2,
                inputs=inputs,
            )
        )
        # the matrix it maximizes, as its loop computes it with corr (W1)
        code = (
            "f1 = in{1}; f2 = in{2}; [~, nx, nz] = size(f1); xs = -7 : 7; zs = -5 : 5; "
            "c = zeros(15, 11); for i = 1 : 15, xo = xs(i); if xo <= 0, a1 = 1 : nx + xo; "
            "a2 = 1 - xo : nx; else, a1 = 1 + xo : nx; a2 = 1 : nx - xo; end; "
            "for j = 1 : 11, zo = zs(j); if zo <= 0, b1 = 1 : nz + zo; b2 = 1 - zo : nz; else, "
            "b1 = 1 + zo : nz; b2 = 1 : nz - zo; end; g1 = f1(:, a1, b1); g2 = f2(:, a2, b2); "
            "k = ~isnan(g1 + g2); c(i, j) = corr(g1(k), g2(k)); end; end; out = {c};"
        )
        cs.append(
            Case(
                f"correlations.{name}",
                code=code,
                args=[Vol(In("a")), Vol(In("b"))],
                python=offsets.xz_correlations,
                inputs=inputs,
                compare=tol(reason=W1, abs=4e-15),
            )
        )
    # the pick from a matrix: XZoffsetEstimation3D's lines after its loop, on matrices made
    # to have several maxima, ties, plateaus and border maxima
    pick = (
        "c = in{1}; BW = imregionalmax(c); BW(1 : end, [1, end]) = false; "
        "BW([1, end], 1 : end) = false; [lmx, lmz] = find(BW); nx = size(c, 1); nz = size(c, 2); "
        "if numel(lmz) > 1, [~, k] = min((lmz - nz / 2) .^ 2 + (lmx - nx / 2) .^ 2); "
        "lmx = lmx(k); lmz = lmz(k); end; xs = -7 : 7; zs = -5 : 5; "
        "if ~isempty(lmz), out = {xs(lmx), zs(lmz)}; else, out = {0, 0}; end"
    )
    for name, mat in PICKS.items():
        cs.append(
            Case(
                f"pick.{name}",
                code=pick,
                args=[In("c")],
                python=offsets.pick_offset,
                py_out=lambda r: [float(r[0]), float(r[1])],
                nargout=2,
                inputs={"c": Value(lambda mat=mat: mat)},
            )
        )
    cs.append(
        Case(
            "estimate.third_argument",
            matlab="XZoffsetEstimation3D",
            args=[np.ones((4, 9, 7)), np.ones((4, 9, 7)), [-1, 0, 1]],
            python=offsets.xz_offset_estimation_3d,
            nargout=2,
            expect_error="MATLAB:UndefinedFunction",
            py_error=(offsets.OffsetError,),
        )
    )
    cs.append(
        Case(
            "estimate.constant",
            matlab="XZoffsetEstimation3D",
            args=[Vol(np.ones((6, 20, 12))), Vol(np.ones((6, 20, 12)))],
            python=offsets.xz_offset_estimation_3d,
            nargout=2,
            expect_error="MATLAB:imregionalmax:expectedNonNaN",
            py_error=(offsets.OffsetError,),
        )
    )
    return cs


CASES = _cases()


@oracle.parametrize(CASES)
def test_matlab(case, tmp_path):
    oracle.check(case, tmp_path)


def test_channel_paths_compare_with_slashes():
    """xz_offset.mat's channels as the port writes them on Windows mask to the Linux texts"""
    m = Masks().plus(*SLASHES)
    assert m.text("<WORK>/t/two/Ex1_syn_z0p5/ch1\\") == "<WORK>/t/two/Ex1_syn_z0p5/ch1/"
    assert m.text("C:\\w\\t/two/ch2\\") == "C:/w/t/two/ch2/"
    assert m.text("<WORK>/t/two/Ex1_syn_z0p5/ch1/") == "<WORK>/t/two/Ex1_syn_z0p5/ch1/"


def test_ranges_are_matlabs():
    """the index ranges of XZoffsetEstimation3D's shifts, 0-based"""
    assert offsets._ranges(-2, 10) == (slice(0, 8), slice(2, 10))
    assert offsets._ranges(0, 10) == (slice(0, 10), slice(0, 10))
    assert offsets._ranges(3, 10) == (slice(3, 10), slice(0, 7))
    assert offsets._ranges(-12, 10) == (slice(0, 0), slice(10, 10))


def test_nearest_of_several_maxima_leans_negative():
    """of two regional maxima at the same distance from (8, 6), MATLAB's 7.5 and 5.5 pick the
    lower index: x offset -1 rather than +1"""
    c = np.zeros((15, 11))
    c[6, 5] = 1.0  # x -1, z 0
    c[8, 5] = 1.0  # x +1, z 0
    k = np.nonzero(c.T)
    d = (k[0] + 1 - 5.5) ** 2 + (k[1] + 1 - 7.5) ** 2
    assert offsets.XZOFF_SHIFTS[int(k[1][np.argmin(d)])] == -1


def test_median_of_one_frame_runs_along_the_row():
    m = np.array([[3.0, -2.0, 5.0]])
    assert offsets._median_rows(m).tolist() == [3.0]
    m = np.array([[3.0, -2.0], [1.0, 4.0], [2.0, 0.0]])
    assert offsets._median_rows(m).tolist() == [2.0, 0.0]


def test_lock_clean_removes_old_tmp_only(tmp_path):
    import os
    import time

    old = tmp_path / "a.tmp"
    new = tmp_path / "sub" / "b.tmp"
    new.parent.mkdir()
    old.write_text("x")
    new.write_text("x")
    t = time.time() - 3600
    os.utime(old, (t, t))
    offsets._lock_clean(str(tmp_path), 30)
    assert not old.exists() and new.exists()


@pytest.mark.parametrize(
    ("flag", "name"),
    [("overwrite", "Overwrite"), ("ds", "DS"), ("s_cmos_camera_flip", "sCMOSCameraFlip")],
)
def test_flags_must_be_logical(flag, name):
    """the registry checks the lab's validators (@islogical), with inputParser's identifier"""
    from petakit5d.params import MatlabArgumentError

    with pytest.raises(MatlabArgumentError, match=f"'{name}'") as e:
        offsets.correct_xz_offset_data(cond.Condition([]), **{flag: 1})
    assert e.value.identifier == "MATLAB:InputParser:ArgumentFailedValidation"


def test_one_channel_of_one_frame(tmp_path):
    """the median of the 1 x 0 offsets is NaN; MATLAB's min and max leave it out: channel 1 is
    padded by 0 (its frame unchanged) and its flag written (NumPy's NaN failed at int(nan))"""
    from petakit5d.io import read_mat, read_tiff

    make_one(tmp_path)
    ds = tmp_path / "one" / "Ex1_syn_z0p5" / "ch1" / "DS"
    (frame,) = sorted(ds.glob("*.tif"))
    before = read_tiff(str(frame))
    _correct(str(tmp_path) + "/", "one/Ex1_syn_z0p5/", ["ch1"], ["gfp"], [])
    assert np.array_equal(read_tiff(str(frame)), before)
    pad = read_mat(str(ds / "xz_offset.mat"))["pad_mat"]
    assert np.nansum(np.abs(np.asarray(pad, dtype=np.float64))) == 0
    assert sorted(p.name for p in ds.iterdir()) == [frame.name, "xz_offset.mat"]


ARGS2 = ("two/Ex1_syn_z0p5/", ["ch1", "ch2"], ["gfp", "rfp"])


def _movie_dir(root) -> Path:
    return Path(root) / "two" / "Ex1_syn_z0p5"


def _state(root) -> dict:
    """each channel's DS frames and its flag's pad_mat"""
    from petakit5d.io import read_mat, read_tiff

    out = {}
    for ch in ("ch1", "ch2"):
        ds = _movie_dir(root) / ch / "DS"
        for p in sorted(ds.glob("*.tif")):
            out[f"{ch}/{p.name}"] = read_tiff(str(p))
        flag = ds / "xz_offset.mat"
        out[f"{ch}/flag"] = np.asarray(read_mat(str(flag))["pad_mat"]) if flag.exists() else None
    return out


def _same_state(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(
        (x is None and y is None)
        or (x is not None and y is not None and np.array_equal(x, y, equal_nan=True))
        for x, y in ((a[k], b[k]) for k in a)
    )


def _restore_frames(root) -> None:
    """what a re-deskew does here: the DS frames rewritten from the raw ones (the frames of
    this synthetic condition are the same), the flags kept"""
    import shutil

    for ch in ("ch1", "ch2"):
        d = _movie_dir(root) / ch
        for p in sorted(d.glob("*.tif")):
            shutil.copy2(p, d / "DS" / p.name)


def _clean(root) -> dict:
    write_condition(Path(root) / "two", ["ch1", "ch2"], 3)
    _correct(str(root) + "/", *ARGS2, [])
    return _state(root)


def test_an_error_before_the_padding_leaves_nothing(tmp_path, monkeypatch):
    """no frame changed: no marker, no lock, no flag; a rerun corrects the movie"""
    clean = _clean(tmp_path / "clean")
    write_condition(tmp_path / "two", ["ch1", "ch2"], 3)
    real = offsets.xz_offset_estimation_3d

    def boom(*a, **k):
        raise MemoryError("out of memory")

    monkeypatch.setattr(offsets, "xz_offset_estimation_3d", boom)
    with pytest.raises(MemoryError):
        _correct(str(tmp_path) + "/", *ARGS2, [])
    m = _movie_dir(tmp_path)
    assert not (m / "ch1" / offsets.FAILED_MARKER).exists()
    assert not list(m.glob("ch*/DS/xz_offset.*"))
    monkeypatch.setattr(offsets, "xz_offset_estimation_3d", real)
    _correct(str(tmp_path) + "/", *ARGS2, [])
    assert _same_state(_state(tmp_path), clean)


def _files(root) -> dict:
    """every file of the movie's folder with its bytes (to see that nothing changed)"""
    out = {}
    for p in sorted(_movie_dir(root).rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = p.read_bytes()
    return out


def _recover(root) -> None:
    """the recovery the error lists: deskew again (here: the frames restored, the flags
    kept, as a re-deskew does), delete the marker, delete each channel's flag"""
    m = _movie_dir(root)
    _restore_frames(root)
    (m / "ch1" / offsets.FAILED_MARKER).unlink(missing_ok=True)
    for f in m.glob("ch*/DS/xz_offset.mat"):
        f.unlink()


def _fails_in_the_second_padding(monkeypatch) -> None:
    real = offsets._pad_frames
    calls = []

    def second_fails(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise MemoryError("out of memory")
        return real(*a, **k)

    monkeypatch.setattr(offsets, "_pad_frames", second_fails)


def _raises_and_changes_nothing(root, overwrite=False) -> None:
    before = _files(root)
    with pytest.raises(offsets.OffsetError, match="partway|while padding") as err:
        _correct(str(root) + "/", *ARGS2, ["Overwrite", True] if overwrite else [])
    assert err.value.identifier == "petakit5d:detection:xzOffsetFailed"
    assert "xz_offset.mat" in str(err.value) and "deskew the movie again" in str(err.value)
    assert _files(root) == before


@pytest.mark.parametrize("overwrite", [False, True])
def test_a_failure_in_the_padding_and_its_recovery(tmp_path, monkeypatch, overwrite):
    """a failure in channel 1's padding after channel 2 was padded and flagged (an overwrite
    run on a corrected, re-deskewed movie too): the marker names the channels, the run's own
    flags and, with overwrite, the older ones are gone; every later run raises and changes
    nothing, with or without overwrite; the recovery the message lists gives the clean run's
    frames and flags (MATLAB leaves its lock only: parity W21)"""
    clean = _clean(tmp_path / "clean")
    write_condition(tmp_path / "two", ["ch1", "ch2"], 3)
    if overwrite:  # (the pipeline's reprocessing: corrected, deskewed again, flags kept)
        _correct(str(tmp_path) + "/", *ARGS2, [])
        _restore_frames(tmp_path)
    _fails_in_the_second_padding(monkeypatch)
    with pytest.raises(MemoryError):
        _correct(str(tmp_path) + "/", *ARGS2, ["Overwrite", True] if overwrite else [])
    monkeypatch.undo()
    m = _movie_dir(tmp_path)
    text = (m / "ch1" / offsets.FAILED_MARKER).read_text()
    assert "MemoryError: out of memory" in text and text.count("(started)") == 1
    assert re.search(r"channels padded: \S*ch2\S*, \S*ch1\S* \(started\)", text)
    assert not list(m.glob("ch*/DS/xz_offset.mat")) and not list(m.glob("ch*/DS/xz_offset.tmp"))
    _raises_and_changes_nothing(tmp_path)
    _raises_and_changes_nothing(tmp_path, overwrite=True)
    _recover(tmp_path)
    _correct(str(tmp_path) + "/", *ARGS2, ["Overwrite", True] if overwrite else [])
    assert _same_state(_state(tmp_path), clean)
    assert not (m / "ch1" / offsets.FAILED_MARKER).exists()


_RUN = """
import os, sys, time
from petakit5d.detection import condition as cond
from petakit5d.detection import offsets
mode, n, ow = sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1"
name = "xz_offset_estimation_3d" if mode == "kill_estimate" else "_pad_frames"
real = getattr(offsets, name)
calls = []
def wrapped(*a, **k):
    calls.append(1)
    if len(calls) == n:
        if mode.startswith("kill"):
            os._exit(9)
        open(sys.argv[5], "w").close()  # (slow: the other run may start now)
        time.sleep(float(sys.argv[6]))
    return real(*a, **k)
setattr(offsets, name, wrapped)
d = cond.load_condition_data(sys.argv[1], ["ch1", "ch2"], ["gfp", "rfp"])
offsets.correct_xz_offset_data(d, overwrite=ow)
"""


def _run_args(root, mode, n, overwrite=False, *extra) -> list:
    import sys

    return [sys.executable, "-c", _RUN, str(root) + "/" + ARGS2[0], mode, str(n),
            "1" if overwrite else "0", *extra]  # fmt: skip


@pytest.mark.parametrize(("kill_at", "overwrite"), [(1, False), (2, False), (2, True)])
def test_a_run_killed_while_padding(tmp_path, kill_at, overwrite):
    """a kill raises nothing: the lock left skips later runs with the warning, changing
    nothing; with the lock deleted they raise, changing nothing (an overwrite run's older
    flags are gone, so the half-padded movie never looks done); the recovery applied right
    after the kill gives the clean run's result (a new process is killed in the first
    channel's padding, channel 2's, or the second, channel 1's)"""
    import subprocess

    clean = _clean(tmp_path / "clean")
    write_condition(tmp_path / "two", ["ch1", "ch2"], 3)
    if overwrite:
        _correct(str(tmp_path) + "/", *ARGS2, [])
        _restore_frames(tmp_path)
    r = subprocess.run(_run_args(tmp_path, "kill", kill_at, overwrite), capture_output=True,
                       text=True, timeout=300)  # fmt: skip
    assert r.returncode == 9, r.stderr[-2000:]
    m = _movie_dir(tmp_path)
    text = (m / "ch1" / offsets.FAILED_MARKER).read_text()  # (the channel in progress named)
    assert text.count("(started)") == 1 and text.count(", ") == kill_at - 1
    assert (m / "ch1" / "DS" / "xz_offset.mat").exists() is False
    assert (m / "ch2" / "DS" / "xz_offset.mat").exists() == (kill_at == 2)
    before = _files(tmp_path)
    for ow in ([], ["Overwrite", True]):
        with pytest.warns(offsets.OffsetWarning, match="nothing changed"):
            _correct(str(tmp_path) + "/", *ARGS2, ow)
    assert _files(tmp_path) == before
    (m / "ch1" / "DS" / "xz_offset.tmp").unlink()
    _raises_and_changes_nothing(tmp_path)
    _recover(tmp_path)
    _correct(str(tmp_path) + "/", *ARGS2, [])
    assert _same_state(_state(tmp_path), clean)


def test_a_run_during_another_run_s_padding_skips_and_touches_nothing(tmp_path):
    """run B reaches the movie while run A pads it: B skips with the lock warning and changes
    nothing; A then finishes with the clean run's result"""
    import subprocess
    import time

    clean = _clean(tmp_path / "clean")
    write_condition(tmp_path / "two", ["ch1", "ch2"], 3)
    ready = tmp_path / "ready"
    a = subprocess.Popen(_run_args(tmp_path, "slow", 2, False, str(ready), "15"),
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)  # fmt: skip
    try:
        t0 = time.time()
        while not ready.exists() and time.time() - t0 < 240 and a.poll() is None:
            time.sleep(0.2)
        assert ready.exists(), a.communicate(timeout=60)[1][-2000:]
        before = _files(tmp_path)
        for ow in ([], ["Overwrite", True]):
            with pytest.warns(offsets.OffsetWarning, match="nothing changed"):
                _correct(str(tmp_path) + "/", *ARGS2, ow)
        assert _files(tmp_path) == before
        _, err = a.communicate(timeout=300)
    finally:
        if a.poll() is None:
            a.kill()
            a.wait()
    assert a.returncode == 0, err[-2000:]
    assert _same_state(_state(tmp_path), clean)
    m = _movie_dir(tmp_path)
    assert not (m / "ch1" / offsets.FAILED_MARKER).exists()
    assert not (m / "ch1" / "DS" / "xz_offset.tmp").exists()


def test_no_padding_without_the_marker(tmp_path, monkeypatch):
    """the marker's first write is strict: if it cannot be written, the run raises before any
    frame is padded, leaving no flag; a rerun corrects the movie"""
    import builtins

    clean = _clean(tmp_path / "clean")
    write_condition(tmp_path / "two", ["ch1", "ch2"], 3)
    frames = {k: v for k, v in _state(tmp_path).items() if not k.endswith("/flag")}
    real_open = builtins.open

    def no_marker(path, mode="r", *a, **k):
        if str(path).endswith(offsets.FAILED_MARKER) and "w" in mode:
            raise OSError(5, "Input/output error")
        return real_open(path, mode, *a, **k)

    monkeypatch.setattr(offsets, "open", no_marker, raising=False)
    with pytest.raises(OSError, match="Input/output error"):
        _correct(str(tmp_path) + "/", *ARGS2, [])
    monkeypatch.undo()
    after = _state(tmp_path)
    assert all(np.array_equal(after[k], v) for k, v in frames.items())
    m = _movie_dir(tmp_path)
    assert (
        not list(m.glob("ch*/DS/xz_offset.*")) and not (m / "ch1" / offsets.FAILED_MARKER).exists()
    )
    _correct(str(tmp_path) + "/", *ARGS2, [])
    assert _same_state(_state(tmp_path), clean)


def test_a_marker_left_on_a_finished_movie_raises(tmp_path):
    """a kill between channel 1's flag and the marker's removal: every run raises and
    changes nothing (the safe direction); the same recovery redoes the movie"""
    clean = _clean(tmp_path / "clean")
    write_condition(tmp_path / "two", ["ch1", "ch2"], 3)
    _correct(str(tmp_path) + "/", *ARGS2, [])
    (_movie_dir(tmp_path) / "ch1" / offsets.FAILED_MARKER).write_text("padding in progress")
    _raises_and_changes_nothing(tmp_path)
    _raises_and_changes_nothing(tmp_path, overwrite=True)
    _recover(tmp_path)
    _correct(str(tmp_path) + "/", *ARGS2, [])
    assert _same_state(_state(tmp_path), clean)


def test_a_lock_left_by_a_killed_run_skips_with_a_warning(tmp_path):
    """a lock without a done flag (a run that was killed, or one still running): the movie is
    skipped, as MATLAB does, but with the port's warning naming the lock, each time"""
    import warnings

    write_condition(tmp_path / "two", ["ch1", "ch2"], 3)
    ds = _movie_dir(tmp_path) / "ch1" / "DS"
    (ds / "xz_offset.tmp").write_text("another run")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("default")
        for _ in range(2):
            _correct(str(tmp_path) + "/", *ARGS2, [])
    got = [w for w in rec if isinstance(w.message, offsets.OffsetWarning)]
    assert len(got) == 2 and "xz_offset.tmp" in str(got[0].message)
    assert got[0].message.identifier == "petakit5d:detection:xzOffsetLocked"
    assert not (ds / "xz_offset.mat").exists() and (ds / "xz_offset.tmp").exists()


def test_a_lock_just_renewed_is_left_though_stat_shows_it_old(tmp_path, stat_shows):
    """the run that holds the lock renewed it a moment ago, and this machine's stat still gives
    its earlier time: the lock isn't cleaned, and the warning gives its real age"""
    write_condition(tmp_path / "two", ["ch1", "ch2"], 3)
    ds = _movie_dir(tmp_path) / "ch1" / "DS"
    (ds / "xz_offset.tmp").write_text("another run")
    stat_shows(ds / "xz_offset.tmp", 1000)
    with pytest.warns(offsets.OffsetWarning, match=r"\(0 minutes old"):
        _correct(str(tmp_path) + "/", *ARGS2, [])
    assert (ds / "xz_offset.tmp").read_text() == "another run"
    assert not (ds / "xz_offset.mat").exists()


def test_channel_1_s_padding_keeps_the_lock_in_its_folder(tmp_path):
    """channel 1's padding replaces its DS folder, which holds the lock: the lock (whoever's)
    is moved into the new folder"""
    from petakit5d.testing.synth import write_tiff

    ds = tmp_path / "DS"
    ds.mkdir()
    write_tiff(ds / "f.tif", np.ones((3, 4, 5), np.float32))
    (ds / "xz_offset.tmp").write_text("another run")
    offsets._pad_frames([str(ds / "f.tif")], str(ds), np.array([[1, 0], [0, 1]]),
                        keep=("xz_offset.tmp",))  # fmt: skip
    assert (ds / "xz_offset.tmp").read_text() == "another run"
    assert sorted(p.name for p in ds.iterdir()) == ["f.tif", "xz_offset.tmp"]


def test_a_run_removes_only_its_own_lock(tmp_path):
    lock = str(tmp_path / "xz_offset.tmp")
    me = offsets._take_lock(lock)
    assert me and offsets._take_lock(lock) is None  # (made atomically: a second take fails)
    with open(lock, "w") as f:
        f.write("another run")  # (a later run took the lock over after it was cleaned)
    offsets._release_lock(lock, me)
    assert os.path.exists(lock)
    with open(lock, "w") as f:
        f.write(me)
    offsets._release_lock(lock, me)
    assert not os.path.exists(lock)


def test_a_run_keeps_another_run_s_lock(tmp_path, monkeypatch):
    """a lock another run took over while this one ran (its own was cleaned as old): channel
    1's padding keeps it in the new folder and the end of this run leaves it"""
    write_condition(tmp_path / "two", ["ch1", "ch2"], 3)
    lock = _movie_dir(tmp_path) / "ch1" / "DS" / "xz_offset.tmp"
    real = offsets._pad_frames

    def taken_over(*a, **k):
        lock.write_text("another run")
        return real(*a, **k)

    monkeypatch.setattr(offsets, "_pad_frames", taken_over)
    _correct(str(tmp_path) + "/", *ARGS2, [])
    assert lock.read_text() == "another run"


@pytest.mark.parametrize("how", ["error", "kill"])
def test_an_overwrite_run_that_stops_in_the_estimate(tmp_path, monkeypatch, how):
    """the pipeline's reprocessing: a corrected movie deskewed again (its flags kept, as
    MATLAB's deskew keeps them), then an overwrite run that fails, or is killed, in its
    estimate: the flags went when it started, so the next run without overwrite redoes the
    correction (the clean result), never skips the unpadded movie"""
    import subprocess

    clean = _clean(tmp_path / "clean")
    write_condition(tmp_path / "two", ["ch1", "ch2"], 3)
    _correct(str(tmp_path) + "/", *ARGS2, [])
    _restore_frames(tmp_path)
    m = _movie_dir(tmp_path)
    assert len(list(m.glob("ch*/DS/xz_offset.mat"))) == 2
    if how == "error":
        real = offsets.xz_offset_estimation_3d
        calls = []

        def second_fails(*a, **k):
            calls.append(1)
            if len(calls) == 2:
                raise MemoryError("out of memory")
            return real(*a, **k)

        monkeypatch.setattr(offsets, "xz_offset_estimation_3d", second_fails)
        with pytest.raises(MemoryError):
            _correct(str(tmp_path) + "/", *ARGS2, ["Overwrite", True])
        monkeypatch.undo()
    else:
        r = subprocess.run(_run_args(tmp_path, "kill_estimate", 2, True), capture_output=True,
                           text=True, timeout=300)  # fmt: skip
        assert r.returncode == 9, r.stderr[-2000:]
        with pytest.warns(offsets.OffsetWarning, match="nothing changed"):
            _correct(str(tmp_path) + "/", *ARGS2, [])
        (m / "ch1" / "DS" / "xz_offset.tmp").unlink()
    assert not list(m.glob("ch*/DS/xz_offset.mat"))
    assert not (m / "ch1" / offsets.FAILED_MARKER).exists()
    _correct(str(tmp_path) + "/", *ARGS2, [])
    assert _same_state(_state(tmp_path), clean)


def test_a_lock_taken_over_stops_the_run_before_its_padding(tmp_path, monkeypatch):
    """the run's lock was cleaned as old and taken by another run: before its first padding
    the run sees the lock is not its own and raises, padding nothing, leaving the other run's
    lock"""
    write_condition(tmp_path / "two", ["ch1", "ch2"], 3)
    frames = {k: v for k, v in _state(tmp_path).items() if not k.endswith("/flag")}
    lock = _movie_dir(tmp_path) / "ch1" / "DS" / "xz_offset.tmp"
    real = offsets.xz_offset_estimation_3d

    def taken_over(*a, **k):
        lock.write_text("another run")
        return real(*a, **k)

    monkeypatch.setattr(offsets, "xz_offset_estimation_3d", taken_over)
    with pytest.raises(offsets.OffsetError, match="taken over") as err:
        _correct(str(tmp_path) + "/", *ARGS2, [])
    assert err.value.identifier == "petakit5d:detection:xzOffsetLockLost"
    after = _state(tmp_path)
    assert all(np.array_equal(after[k], v) for k, v in frames.items())
    assert lock.read_text() == "another run"
    assert not (_movie_dir(tmp_path) / "ch1" / offsets.FAILED_MARKER).exists()


def test_the_lock_s_time_follows_the_run_s_progress(tmp_path, monkeypatch):
    """the lock's time is refreshed after each frame of the estimate (and each channel's
    padding): the age rule measures the time since the last progress"""
    import time

    write_condition(tmp_path / "two", ["ch1", "ch2"], 3)
    lock = _movie_dir(tmp_path) / "ch1" / "DS" / "xz_offset.tmp"
    real = offsets.xz_offset_estimation_3d
    ages = []

    def watch(*a, **k):
        ages.append(time.time() - os.path.getmtime(lock))
        old = time.time() - 3600
        os.utime(lock, (old, old))
        return real(*a, **k)

    monkeypatch.setattr(offsets, "xz_offset_estimation_3d", watch)
    _correct(str(tmp_path) + "/", *ARGS2, [])
    assert len(ages) == 3 and all(a < 600 for a in ages[1:])


def test_a_missing_ds_folder_after_a_kill_raises_the_port_s_error(tmp_path):
    """a kill between channel 1's rmtree and its replace leaves no DS folder and the marker:
    the port's error with the recovery, not the lock's FileNotFoundError"""
    import shutil

    write_condition(tmp_path / "two", ["ch1", "ch2"], 3)
    m = _movie_dir(tmp_path)
    (m / "ch1" / offsets.FAILED_MARKER).write_text("padding in progress")
    shutil.rmtree(m / "ch1" / "DS")
    with pytest.raises(offsets.OffsetError) as err:
        _correct(str(tmp_path) + "/", *ARGS2, [])
    assert err.value.identifier == "petakit5d:detection:xzOffsetFailed"


@pytest.mark.skipif(os.name == "nt" or getattr(os, "geteuid", lambda: 1)() == 0,
                    reason="read-only folders as a user only")  # fmt: skip
def test_a_finished_movie_in_a_read_only_folder_is_done(tmp_path):
    """every flag, no marker, no overwrite: skipped as done before any lock is made (MATLAB's
    test), so another user's finished movie is no error"""
    write_condition(tmp_path / "two", ["ch1", "ch2"], 3)
    _correct(str(tmp_path) + "/", *ARGS2, [])
    ds = _movie_dir(tmp_path) / "ch1" / "DS"
    before = _files(tmp_path)
    os.chmod(ds, 0o555)
    try:
        _correct(str(tmp_path) + "/", *ARGS2, [])
    finally:
        os.chmod(ds, 0o755)
    assert _files(tmp_path) == before
