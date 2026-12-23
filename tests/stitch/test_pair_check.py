"""Tests of the pair check of the stitching's registration (petakit5d.stitch.pair_check, parity
row ST5, Python-only): the rule against a plain version of it, made-up grids with wrong pairs,
the pairs that alone hold parts together, and shift_assignment, stitch_volume and stitch_dataset
with and without it: the same shifts and files, one warning, the list beside the registration,
whatever fails in the check, and what the caller of a cluster run hears.
"""

from __future__ import annotations

import errno
import io
import json
import os
import shutil
import sys
import time
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from petakit5d.io import read_mat, read_zarr
from petakit5d.io.matfile import write_mat
from petakit5d.params import MatlabArgumentError
from petakit5d.stitch import assignment as sa
from petakit5d.stitch import dataset as SD
from petakit5d.stitch import geometry
from petakit5d.stitch import pair_check as pc
from petakit5d.stitch import volume as V
from petakit5d.testing import slurm_fake, synth
from petakit5d.testing.synth import CounterRNG

fake_slurm = slurm_fake.fake_slurm  # (the fixture)

VOX = np.array([0.1, 0.1, 0.3])
PX = 0.108
NAME = "Scan_Iter_0000_0000_CamA_ch0_CAM1_stack0000_488nm_0000000msec_0000000000msecAbs"


# --- the rule, written plainly ----------------------------------------------------------------


def plain_rule(i, j, d, c, n, vox, limit=40.0):
    """the rule with a pseudoinverse of all tiles' pairs made again for each pair left out:
    [(pair, misfit, predicted shift, rivals)].
    (pinv's rcond: each part of the tiles gives an eigenvalue 0, computed as 0 or about 1e-15
    depending on the BLAS. The default cutoff, 1e-15 of the largest, can keep it, and single links
    then get misfits of any size. The others are above 0.01 for up to 29 tiles.)"""
    scale = np.asarray(vox) / vox[0]
    keep = np.ones(len(i), bool)
    out = []

    def fit(q):
        a = np.zeros((len(q), n))
        a[np.arange(len(q)), j[q]] = 1
        a[np.arange(len(q)), i[q]] = -1
        inv = np.linalg.pinv(a.T @ a, rcond=1e-10, hermitian=True)
        return inv @ (a.T @ d[q]), np.einsum("ij,jk,ik->i", a, inv, a)

    while True:
        q = np.flatnonzero(keep)
        x, h = fit(q)
        res = d[q] - (x[j[q]] - x[i[q]])
        free = h < 1 - 1e-6
        loo = np.zeros(len(q))
        loo[free] = np.linalg.norm(res[free] * scale, axis=1) / (1 - h[free])
        if loo.max(initial=0) <= limit:
            return out
        # (of equal misfits, as pairs in a row have, the lowest correlation)
        p = min(np.flatnonzero(loo >= loo.max() * (1 - 1e-9)), key=lambda v: c[q[v]])
        chain, tiles = {p}, {i[q[p]], j[q[p]]}
        grown = True
        while grown:
            grown = False
            for v in np.flatnonzero(loo >= 0.75 * loo[p]):
                if v not in chain and (i[q[v]] in tiles or j[q[v]] in tiles):
                    chain.add(int(v))
                    tiles |= {i[q[v]], j[q[v]]}
                    grown = True
        b = min(sorted(chain), key=lambda v: c[q[v]])
        g = q[b]
        x2, _ = fit(q[q != g])
        out.append((int(g), loo[b], x2[j[g]] - x2[i[g]], sorted(q[v] for v in chain if v != b)))
        keep[g] = False


def grid_pairs(a, b):
    right = [(r * a + k, r * a + k + 1) for r in range(b) for k in range(a - 1)]
    down = [(r * a + k, (r + 1) * a + k) for r in range(b - 1) for k in range(a)]
    return np.array(right + down)


def grid_case(rng, a, b, nbad, bad_corr=0.6, noise=3.0):
    """a grid of tiles at true offsets, its pairs' measured shifts (noise in xy pixels) and
    correlations, ``nbad`` of them wrong by 40 to 140 px in x and y"""
    ij = grid_pairs(a, b)
    i, j = ij.T
    x = rng.normal(0, 15, (a * b, 3)) * [1, 1, 0.3]
    d = x[j] - x[i] + np.round(rng.normal(0, noise, (len(ij), 3)) * [1, 1, 0.3])
    c = rng.uniform(0.8, 0.99, len(ij))
    bad = rng.choice(len(ij), nbad, replace=False)
    sign = rng.choice([-1, 1], (nbad, 3))
    d[bad] += sign * rng.uniform(40, 140, (nbad, 3)) * [1, 1, 0.05]
    c[bad] = bad_corr
    return ij, d, c, {tuple(v) for v in ij[bad].tolist()}


def flagged(result):
    return {tuple(s["tiles"]) for s in result["contradicting_pairs"]}


def components(ij, n):
    g = list(range(n))

    def root(t):
        while g[t] != t:
            t = g[t]
        return t

    for a, b in ij:
        g[root(a)] = root(b)
    return len({root(t) for t in range(n)})


# --- the rule ---------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(4))
def test_the_rule_equals_its_plain_version(seed):
    """random graphs of several parts, loops and single links, many wrong pairs"""
    rng = np.random.default_rng(seed)
    some = 0
    for _ in range(40):
        n = int(rng.integers(3, 30))
        m = int(rng.integers(2, 2 * n + 2))
        ij = np.unique(np.sort(rng.integers(0, n, (m, 2)), axis=1), axis=0)
        ij = ij[ij[:, 0] != ij[:, 1]]
        if not len(ij):
            continue
        x = rng.normal(0, 15, (n, 3))
        d = x[ij[:, 1]] - x[ij[:, 0]] + rng.normal(0, 3, (len(ij), 3))
        wrong = rng.random(len(ij)) < 0.3
        d[wrong] += rng.normal(0, 80, (int(wrong.sum()), 3)) * [1, 1, 0.1]
        c = rng.uniform(0.3, 1, len(ij))
        want = {
            tuple(ij[g].tolist()): (m, p, {tuple(ij[r].tolist()) for r in rv})
            for g, m, p, rv in plain_rule(ij[:, 0], ij[:, 1], d, c, n, VOX)
        }
        got = pc.contradicting_pairs(ij, d, c, VOX)["contradicting_pairs"]
        assert {tuple(s["tiles"]) for s in got} == set(want)
        for s in got:
            misfit, predicted, rivals = want[tuple(s["tiles"])]
            assert abs(s["misfit_px"] - misfit) < 0.02
            assert np.abs(np.array(s["predicted_shift_xyz"]) - predicted).max() < 0.02
            assert {tuple(r["tiles"]) for r in s["rivals"]} == rivals
        some += len(got)
    assert some > 50


@pytest.mark.parametrize("a, b", [(2, 2), (3, 4), (6, 6)])
def test_made_up_grids(a, b):
    """(T1) no pair named without a wrong one; one wrong pair that correlates lowest is named,
    alone, in every grid"""
    rng = np.random.default_rng(5)
    for _ in range(150):
        ij, d, c, _ = grid_case(rng, a, b, 0)
        assert not flagged(pc.contradicting_pairs(ij, d, c, VOX))
    for _ in range(150):
        ij, d, c, bad = grid_case(rng, a, b, 1)
        assert flagged(pc.contradicting_pairs(ij, d, c, VOX)) == bad


def test_single_links_are_never_named():
    """(T2) the number of connected parts stays, whatever is left out"""
    rng = np.random.default_rng(6)
    left_out = 0
    for _ in range(1000):
        n = int(rng.integers(2, 16))
        ij = np.unique(np.sort(rng.integers(0, n, (int(rng.integers(1, 2 * n)), 2)), 1), axis=0)
        ij = ij[ij[:, 0] != ij[:, 1]]
        d = rng.normal(0, 100, (len(ij), 3))
        out = flagged(pc.contradicting_pairs(ij, d, rng.uniform(0.3, 1, len(ij)), VOX))
        rest = [p for p in map(tuple, ij.tolist()) if p not in out]
        assert components(rest, n) == components(ij.tolist(), n)
        left_out += len(out)
    assert left_out > 1000


def test_values_of_a_named_pair():
    """a 2 x 2 grid: the wrong pair's misfit is the whole error, its rivals the other three"""
    ij = grid_pairs(2, 2)
    d = np.zeros((4, 3))
    c = np.array([0.9, 0.95, 0.9, 0.67])
    k = ij.tolist().index([1, 3])
    c[k], c[3 - k] = 0.67, 0.9
    d[k] = [60, 0, 10]
    r = pc.contradicting_pairs(ij, d, c, VOX)
    assert r["pair_num"] == 4 and r["unchecked_pair_num"] == 0 and r["limit_px"] == [40, 40, 40]
    (s,) = r["contradicting_pairs"]
    assert s["tiles"] == [1, 3] and s["clear"] and s["xcorr"] == 0.67
    # (z in xy pixels: 10 voxels of 0.3 are 30)
    assert s["misfit_px"] == round(float(np.hypot(60, 30)), 2)
    assert s["shift_xyz"] == [60, 0, 10] and s["predicted_shift_xyz"] == [0, 0, 0]
    assert len(s["rivals"]) == 3
    assert s["over_limit"] == round(float(np.hypot(60, 30)) / 40, 3)
    # the error of 60 spread over the loop: 0, 15, 30, 45; the farthest from their median 22.5
    assert s["moves_px"] == round(float(np.hypot(60, 30)) * 0.375, 2)
    # rivals that correlate about as well: not clear
    c[k] = 0.85
    (s,) = pc.contradicting_pairs(ij, d, c, VOX)["contradicting_pairs"]
    assert s["tiles"] == [1, 3] and not s["clear"]
    text = pc.describe("v", {**r, "contradicting_pairs": [s]})
    assert "or a neighboring match is the wrong one" in text


def test_inputs_without_an_answer():
    """no pairs, one pair, a tree, values that are not numbers"""
    none = pc.contradicting_pairs(np.zeros((0, 2)), np.zeros((0, 3)), [], VOX)
    assert none["pair_num"] == 0 and not none["contradicting_pairs"]
    assert not flagged(pc.contradicting_pairs([[0, 1]], [[500, 0, 0]], [0.9], VOX))
    ij = np.array([[0, 1], [1, 2], [1, 3]])
    assert not flagged(pc.contradicting_pairs(ij, np.eye(3) * 500, [0.9] * 3, VOX))
    ij = grid_pairs(2, 2)
    d = np.zeros((4, 3))
    d[1, 0] = 90
    c = np.array([0.9, np.nan, 0.9, 0.9])
    (s,) = pc.contradicting_pairs(ij, d, c, VOX)["contradicting_pairs"]
    assert s["tiles"] == ij[1].tolist() and s["xcorr"] is None
    assert "correlation none" in pc.describe("v", {"pair_num": 4, "limit_px": [40.0] * 3,
                                                   "contradicting_pairs": [s]})  # fmt: skip
    d[1, 0] = np.nan
    r = pc.contradicting_pairs(ij, d, c, VOX)
    assert r["pair_num"] == 3 and not r["contradicting_pairs"]


def test_parts_above_the_limit_of_tiles_are_not_checked(monkeypatch):
    rng = np.random.default_rng(7)
    ij, d, c, bad = grid_case(rng, 3, 3, 1)
    ij2, d2, c2, _ = grid_case(rng, 4, 4, 1)
    monkeypatch.setattr(pc, "MAX_TILES", 9)
    r = pc.contradicting_pairs(np.vstack([ij, ij2 + 9]), np.vstack([d, d2]), np.r_[c, c2], VOX)
    assert flagged(r) == bad
    assert r["pair_num"] == len(ij) and r["unchecked_pair_num"] == len(ij2)


def test_pairs_without_a_measurement_are_not_part_of_the_check():
    """no shift and correlation 1 (too little data in the overlap): never named, never a rival,
    and no reason to name a neighbor, whatever the tiles' true offsets"""
    rng = np.random.default_rng(10)
    for a, b in ((2, 2), (3, 4), (6, 6)):
        for _ in range(50):
            ij, d, c, _ = grid_case(rng, a, b, 0)
            d[:, 1] += 100 * (ij[:, 1] - ij[:, 0] == 1)
            k = int(rng.integers(len(ij)))
            d[k], c[k] = 0, 1
            r = pc.contradicting_pairs(ij, d, c, VOX)
            assert not flagged(r)
            assert r["pair_num"] == len(ij) - 1 and r["unmeasured_pair_num"] == 1
    # beside a wrong pair: named without it as a rival
    ij, d, c, bad = grid_case(rng, 6, 6, 1)
    k = next(k for k, p in enumerate(ij.tolist()) if tuple(p) not in bad)
    d[k], c[k] = 0, 1
    r = pc.contradicting_pairs(ij, d, c, VOX)
    assert flagged(r) == bad
    assert ij[k].tolist() not in [v["tiles"] for s in r["contradicting_pairs"] for v in s["rivals"]]
    # no shift with another correlation, or a shift with correlation 1, is a measurement
    ij = grid_pairs(2, 2)
    d = np.zeros((4, 3))
    d[2, 0], c = 90, np.array([0.9, 0.9, 1.0, 0.9])
    assert pc.contradicting_pairs(ij, d, c, VOX)["unmeasured_pair_num"] == 0


def test_the_limit_of_each_axis():
    """40 xy pixels, or 8 registration steps where they are more, each axis by its own"""
    ij = grid_pairs(2, 2)
    c = np.array([0.9, 0.5, 0.9, 0.9])
    thick = (0.1, 0.1, 1.0)

    def check(shift, vox=thick, **kw):
        d = np.zeros((4, 3))
        d[1] = shift
        return pc.contradicting_pairs(ij, d, c, vox, **kw)

    # planes of 10 px: 80 px along z, still 40 px in x and y
    assert check([0, 0, 0])["limit_px"] == [40, 40, 80]
    assert not flagged(check([0, 0, 7])) and flagged(check([0, 0, 9]))
    assert not flagged(check([39, 0, 0])) and flagged(check([41, 0, 0]))
    # together: the parts of the limits add up as squares
    assert not flagged(check([28, 0, 5])) and flagged(check([30, 0, 6]))
    (s,) = check([30, 0, 6])["contradicting_pairs"]
    assert s["misfit_px"] == round(float(np.hypot(30, 60)), 2)
    assert s["over_limit"] == round(float(np.hypot(30 / 40, 60 / 80)), 3)
    text = pc.describe("v", check([0, 0, 9]))
    assert "by more than the limit (40, 40, 80 px along x, y, z)" in text
    # the registration's downsampling; up to 5 voxels the 40 px stay
    assert check([0, 0, 0], VOX, steps=(2, 5, 1))["limit_px"] == [40, 40, 40]
    assert check([0, 0, 0], VOX, steps=(8, 6, 2))["limit_px"] == [64, 48, 48]
    assert not flagged(check([63, 0, 0], VOX, steps=(8, 8, 1)))
    assert flagged(check([65, 0, 0], VOX, steps=(8, 8, 1)))


@pytest.mark.parametrize("vox, steps", [((0.1, 0.1, 1.0), (2, 2, 1)), ((0.1,) * 3, (8, 8, 8))])
def test_coarse_steps_give_no_warning_without_a_wrong_match(vox, steps):
    """errors of one registration step (one sd) in every pair; the limit of 40 px alone would
    warn in many of these grids"""
    rng = np.random.default_rng(11)
    warned = plain = 0
    for _ in range(100):
        ij = grid_pairs(4, 4)
        x = np.round(rng.normal(0, 15, (16, 3)))
        d = x[ij[:, 1]] - x[ij[:, 0]] + rng.normal(0, 1, (len(ij), 3)) * steps
        d, c = np.round(d / steps) * steps, rng.uniform(0.6, 0.95, len(ij))
        warned += bool(flagged(pc.contradicting_pairs(ij, d, c, vox, steps=steps)))
        plain += bool(flagged(pc.contradicting_pairs(ij, d, c, vox, steps=(0, 0, 0))))
    assert warned <= 2 and plain > 10


def test_the_warning_names_the_other_cause_and_drops_nothing():
    """a sample that moved looks the same; look at the volume; no advice to leave pairs out"""
    r = pc.contradicting_pairs(*wrong_square(), VOX)
    text = pc.describe("vol", r)
    assert text.startswith("vol: 1 of 4 measured tile matches contradicts the others by more than ")
    assert "a sample that moved between the tiles, which looks the same here" in text
    assert "Check the stitched volume at these tiles (numbers from 0; shifts in voxels)" in text
    assert "it moves tiles by up to" in text
    for word in ("without it", "leave", "drop", "remove", "thresh"):
        assert word not in text


def test_the_warning_names_at_most_five_pairs():
    rng = np.random.default_rng(8)
    ij, d, c, _ = grid_case(rng, 12, 12, 9)
    r = pc.contradicting_pairs(ij, d, c, VOX)
    k = len(r["contradicting_pairs"])
    assert k > 5
    misfits = [s["over_limit"] for s in r["contradicting_pairs"]]
    assert misfits == sorted(misfits, reverse=True)
    text = pc.describe("vol", r, "/mnt/projects/list.json")
    assert text.count("correlation") == 5
    assert f"{k - 5} more; all in /mnt/projects/list.json" in text


def test_the_check_is_fast():
    """60 pairs and 400 tiles; the bounds are far above what it takes (0.002 and 0.04 s)"""
    rng = np.random.default_rng(9)
    for a, limit in ((6, 0.05), (20, 2.0)):
        ij, d, c, _ = grid_case(rng, a, a, 2)
        pc.contradicting_pairs(ij, d, c, VOX)
        t = []
        for _ in range(5):
            t0 = time.perf_counter()
            pc.contradicting_pairs(ij, d, c, VOX)
            t.append(time.perf_counter() - t0)
        assert min(t) < limit


# --- shift_assignment -------------------------------------------------------------------------


def problem(root, method="grid", seed=1, gx=4, gy=3, wrong=True, stitch_2d=False, locs=None):
    """shift_assignment's arguments for a grid of tiles whose registration results are in
    ``root/xcorr/vol`` (only the first tile exists, so that reading another one fails): shifts
    near true offsets, one pair (``wrong``: an inner one, or its tiles)
    90 voxels off with the lowest correlation"""
    r = CounterRNG(seed, "pair_check")
    idx = np.array([(x, y, 0) for x in range(gx) for y in range(gy)], dtype=np.float64)
    n = len(idx)
    size = (1 if stitch_2d else 20, 64, 72)
    vs = np.array([0.108, 0.108, 0.25])
    ext = np.array([72, 64, size[0]], dtype=np.float64)
    xyz = idx * (ext - 1 - np.array([10, 12, 0])) * vs
    cub = np.hstack([xyz, xyz + (ext - 1) * vs])
    om, regions = geometry.find_overlaps(cub, stitch_2d)
    tidx = np.column_stack([idx, np.ones(n) if locs is None else locs])
    true = np.floor(r.uniform((n, 3)) * 9) - 4
    if stitch_2d:
        true[:, 2] = 0
    xd = root / "xcorr" / "vol"
    xd.mkdir(parents=True)
    paths = [str(root / f"tile_{k}.tif") for k in range(n)]
    synth.write_tiff(paths[0], np.ones(size, np.uint16))
    bad = None
    for i in range(n):
        js = np.flatnonzero(om[i])
        if method in ("grid", "test", "group"):
            # (no pairs that touch only at a corner)
            js = js[np.abs(idx[js] - idx[i]).sum(axis=1) == 1]
        if not js.size:
            continue
        shift = true[js] - true[i]
        xc = 0.6 + 0.3 * r.uniform(js.size)
        near = np.abs(idx[js] - idx[i]).sum(axis=1) == 1
        if wrong is True and bad is None and i >= n // 3 and near.any():
            wrong = (i, int(js[near][0]))
        if wrong and wrong is not True and wrong[0] == i:
            k = js.tolist().index(wrong[1])
            shift[k, 0] += 90
            xc[k] = 0.4
            bad = (i, int(js[k]))
        flag = (0.5 - (xyz[i] > xyz[js])) * 2
        write_mat(
            str(xd / f"xcorr_tile_{i + 1}.mat"),
            {
                "relative_shift_mat": shift * flag,
                "max_xcorr_mat": xc.reshape(-1, 1),
                "pair_indices": np.column_stack([np.full(js.size, i + 1.0), js + 1.0]),
            },
        )
    args = (paths, f"{xd}/", np.tile(size, (n, 1)), xyz, vs, "z,y,x", om, regions, (10, 20, 20),
            (1, 1, 1), 0.25, tidx, method, stitch_2d)  # fmt: skip
    return args, bad


def solver_calls(monkeypatch):
    """the arguments of each method's solver, as copies"""
    calls = []
    for name in ("local_assignment", "global_assignment", "grid_assignment",
                 "group_assignment", "grid_assignment_test"):  # fmt: skip
        real = getattr(sa, name)

        def spy(*a, _real=real, _name=name, **kw):
            calls.append((_name, [np.array(v) for v in a if isinstance(v, (np.ndarray, float))]))
            return _real(*a, **kw)

        monkeypatch.setattr(sa, name, spy)
    return calls


def contradictions(record):
    return [w for w in record if getattr(w.message, "identifier", "") == pc.WARNING_ID]


def quiet(*args, **kw):
    """shift_assignment without a warning"""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = sa.shift_assignment(*args, **kw)
    assert not [str(w.message) for w in rec]
    return out


@pytest.mark.parametrize("method", sa.METHODS)
@pytest.mark.parametrize("wrong", [True, False])
@pytest.mark.parametrize("stitch_2d", [True, False])
def test_shifts_are_the_same_with_and_without_the_check(tmp_path, monkeypatch, method, wrong,
                                                        stitch_2d):  # fmt: skip
    """(T3) every method gets the same tables and gives the same shifts, bit for bit; one
    warning with the wrong pair and its list, or neither"""
    args, bad = problem(tmp_path, method, wrong=wrong, stitch_2d=stitch_2d)
    listed = tmp_path / "xcorr" / "vol" / sa.PAIR_CHECK_FILE
    calls = solver_calls(monkeypatch)
    out = {}
    for mode in ("none", "warn"):
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            out[mode] = sa.shift_assignment(*args, pair_check=mode)
        found = contradictions(rec)
        assert len(found) == (1 if wrong and mode == "warn" else 0)
        assert listed.exists() == bool(found)
    for a, b in zip(out["none"], out["warn"], strict=True):
        assert a.tobytes() == b.tobytes()
    half = len(calls) // 2
    assert half and [c[0] for c in calls[:half]] == [c[0] for c in calls[half:]]
    for (_, a), (_, b) in zip(calls[:half], calls[half:], strict=True):
        assert [v.tobytes() for v in a] == [v.tobytes() for v in b]
    if wrong:
        data = json.loads(listed.read_text(encoding="utf-8"))
        (s,) = data["contradicting_pairs"]
        assert tuple(s["tiles"]) == bad
        assert s["tile_files"] == [f"tile_{t}.tif" for t in bad]
        tidx = args[11]
        assert s["tile_idx"] == [tidx[t, :3].tolist() for t in bad]
        text = str(found[0].message)
        assert text.startswith("vol: 1 of ") and str(listed).replace("\\", "/") in text
        a, b = (", ".join(f"{v:g}" for v in tidx[t, :3]) for t in bad)
        assert f"({a}) and ({b}): correlation 0.40" in text


def test_the_default_is_to_warn(tmp_path):
    args, _ = problem(tmp_path)
    with pytest.warns(sa.AssignmentWarning, match="1 of 17 measured tile matches contradicts"):
        sa.shift_assignment(*args)


def test_an_earlier_list_goes_when_nothing_contradicts(tmp_path):
    args, _ = problem(tmp_path, wrong=False)
    listed = tmp_path / "xcorr" / "vol" / sa.PAIR_CHECK_FILE
    listed.write_text("{}")
    sa.shift_assignment(*args)
    assert not listed.exists()
    assert not [p for p in os.listdir(listed.parent) if not p.startswith("xcorr_tile_")]


def test_a_pair_below_the_threshold_is_not_checked(tmp_path):
    args, _ = problem(tmp_path)
    quiet(*args[:10], 0.5, *args[11:])


def test_the_test_method_s_pairs_between_locations_are_not_checked(tmp_path):
    """('test' gives them weight 0; the grid method uses them)"""
    locs = np.repeat([1.0, 2.0], 6)
    args, bad = problem(tmp_path, locs=locs, wrong=(4, 7))
    assert bad == (4, 7) and locs[4] != locs[7]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        sa.shift_assignment(*args)
        assert len(contradictions(rec)) == 1
        assert "location" in str(contradictions(rec)[0].message)
        sa.shift_assignment(*args[:12], "test", False)
        assert len(contradictions(rec)) == 1


def test_one_and_two_tiles_have_nothing_to_check(tmp_path):
    """(T6)"""
    for k, (gx, gy) in enumerate(((1, 1), (2, 1))):
        for method in ("grid", "global", "local"):
            args, _ = problem(tmp_path / f"{k}{method}", method, gx=gx, gy=gy, wrong=False)
            quiet(*args)


def test_the_registration_s_steps_reach_the_check(tmp_path, monkeypatch):
    """its downsampling, in the order x, y, z"""
    args, _ = problem(tmp_path)
    got = []
    real = pc.contradicting_pairs
    monkeypatch.setattr(pc, "contradicting_pairs", lambda *a, **k: got.append(k) or real(*a, **k))
    assert args[9] == (1, 1, 1)
    # (the wrong pair, 90 px off along x, is within 8 steps of 12)
    quiet(*args[:9], (4, 2, 12), *args[10:])
    assert got[0]["steps"].tolist() == [12, 2, 4]


def test_the_steps_of_the_registration():
    """the MIP slabs of large tiles are registered in whole poolings of theirs"""
    ds = np.array([3.0, 2.0, 1.0])
    assert sa._registration_steps(ds, None).tolist() == [3, 2, 1]
    assert sa._registration_steps(np.array([2.0]), None).tolist() == [2, 2, 2]
    assert sa._registration_steps(ds, [16, 16, 16]).tolist() == [3, 2, 1]
    assert sa._registration_steps(ds, [16, 16, 16, 1, 4, 4]).tolist() == [3, 4, 4]


def test_tiles_without_indices_are_named_by_number(tmp_path):
    """stitch_volume without tile_idx: all indices 0"""
    args, bad = problem(tmp_path, "local")
    with pytest.warns(sa.AssignmentWarning) as rec:
        sa.shift_assignment(*args[:11], np.zeros_like(args[11]), "local", False)
    text = str(contradictions(rec)[0].message)
    assert f"  {bad[0]} and {bad[1]}: correlation" in text and "(numbers from 0;" in text


# --- whatever fails in the check, the stitch goes on ------------------------------------------


def read_only(folder):
    """a folder nothing can be written to (or a skip where this user can)"""
    os.chmod(folder, 0o555)
    if os.name == "nt" or os.access(folder, os.W_OK):
        os.chmod(folder, 0o755)
        pytest.skip("this user writes to read-only folders")


def fails(monkeypatch, what, folder):
    """makes one thing fail; the printed line's text"""
    listed = folder / sa.PAIR_CHECK_FILE

    def error(err):
        def f(*a, **k):
            raise err

        return f

    if what == "check":
        listed.write_text("{}")
        monkeypatch.setattr(pc, "_inverse", error(np.linalg.LinAlgError("Singular\nmatrix")))
        return "check did not run, the stitching goes on without it: LinAlgError: Singular matrix"
    if what == "memory":
        monkeypatch.setattr(pc, "_inverse", error(MemoryError("no memory")))
        return "check did not run, the stitching goes on without it: MemoryError: no memory"
    if what == "text":
        monkeypatch.setattr(pc, "describe", error(KeyError("tiles")))
        return "check did not run, the stitching goes on without it: KeyError"
    if what == "read-only":
        read_only(folder)
        return "could not be written: PermissionError"
    if what == "folder there":
        listed.mkdir()
        return "could not be written: "
    if what == "full disk":
        listed.write_text("an earlier one")

        def full(o, fh, **k):
            fh.write("{")
            fh.flush()
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(sa.json, "dump", full)
        return "could not be written: OSError: [Errno 28] No space left on device"
    # (Windows: another process reads the list)
    real = os.replace

    def in_use(a, b):
        if str(b).endswith(sa.PAIR_CHECK_FILE):
            raise PermissionError("in use")
        real(a, b)

    monkeypatch.setattr(sa.os, "replace", in_use)
    return "could not be written: PermissionError: in use"


@pytest.mark.parametrize(
    "what", ["check", "memory", "text", "read-only", "folder there", "full disk", "in use"]
)
def test_an_error_in_the_check_does_not_reach_the_stitch(tmp_path, monkeypatch, capsys, what):
    """the same shifts, one line that says why, nothing left behind; the warning still comes
    where only the list fails"""
    args, _ = problem(tmp_path)
    folder = tmp_path / "xcorr" / "vol"
    want = sa.shift_assignment(*args, pair_check="none")
    line = fails(monkeypatch, what, folder)
    capsys.readouterr()
    try:
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            got = sa.shift_assignment(*args)
    finally:
        os.chmod(folder, 0o755)
    assert [v.tobytes() for v in got] == [v.tobytes() for v in want]
    out = capsys.readouterr().out
    said = [v for v in out.splitlines() if "did not run" in v or "could not be" in v]
    assert len(said) == 1 and line in said[0]
    assert len(contradictions(rec)) == (0 if "did not run" in line else 1)
    left = [p for p in os.listdir(folder) if not p.startswith("xcorr_tile_")]
    assert left == ([sa.PAIR_CHECK_FILE] if what == "folder there" else [])


@pytest.mark.parametrize("mode", ["warn", "none"])
def test_an_earlier_list_that_can_not_be_removed(tmp_path, capsys, mode):
    args, _ = problem(tmp_path, wrong=False)
    folder = tmp_path / "xcorr" / "vol"
    (folder / sa.PAIR_CHECK_FILE).write_text("{}")
    read_only(folder)
    try:
        quiet(*args, pair_check=mode)
    finally:
        os.chmod(folder, 0o755)
    said = [v for v in capsys.readouterr().out.splitlines() if "could not be" in v]
    assert len(said) == 1 and "removed (it is of an earlier registration): Permission" in said[0]


def test_another_process_removes_the_list_first(tmp_path, monkeypatch, capsys):
    args, _ = problem(tmp_path, wrong=False)
    listed = tmp_path / "xcorr" / "vol" / sa.PAIR_CHECK_FILE
    listed.write_text("{}")
    real = os.remove

    def remove(path, **k):
        real(path, **k)
        if str(path).endswith(sa.PAIR_CHECK_FILE):
            real(path, **k)

    monkeypatch.setattr(sa.os, "remove", remove)
    quiet(*args)
    assert not listed.exists() and "could not" not in capsys.readouterr().out


def test_the_warning_is_printed_where_warnings_are_errors(tmp_path, capsys):
    args, _ = problem(tmp_path)
    want = sa.shift_assignment(*args, pair_check="none")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = sa.shift_assignment(*args)
    assert [v.tobytes() for v in got] == [v.tobytes() for v in want]
    assert "vol: 1 of 17 measured tile matches contradicts" in capsys.readouterr().out


def test_a_line_the_output_can_not_take(monkeypatch):
    raw = io.BytesIO()
    out = io.TextIOWrapper(raw, encoding="ascii")
    monkeypatch.setattr(sys, "stdout", out)
    sa._say("tile \u00b5")
    out.flush()
    assert raw.getvalue().split() == [b"'tile", b"\\xb5'"]
    out.close()
    sa._say("nowhere to go")


def test_none_removes_an_earlier_list(tmp_path):
    """(else the end of a later cluster run takes it for this registration's)"""
    args, _ = problem(tmp_path)
    listed = tmp_path / "xcorr" / "vol" / sa.PAIR_CHECK_FILE
    listed.write_text("{}")
    quiet(*args, pair_check="none")
    assert not listed.exists()


@pytest.mark.parametrize("value", ["drop", "Warn", "", None, True])
def test_other_values_are_refused(tmp_path, value):
    args, _ = problem(tmp_path)
    with pytest.raises(pc.PairCheckError, match="'warn' or 'none'") as e:
        sa.shift_assignment(*args, pair_check=value)
    assert e.value.identifier == "petakit5d:stitch:badPairCheck"
    calls = [
        lambda: V.stitch_volume([str(tmp_path / "a.tif")], [[0, 0, 0]], pair_check=value),
        lambda: SD.stitch_dataset(f"{tmp_path}/", str(tmp_path / "a.csv"), pair_check=value),
    ]
    for call in calls:
        # (what is not text: the registry's check)
        text = isinstance(value, str)
        with pytest.raises(pc.PairCheckError if text else MatlabArgumentError):
            call()
    assert not (tmp_path / "matlab_stitch").exists()


# --- a time series ----------------------------------------------------------------------------


def write_series(data, n=2, cams="A"):
    """n time points of 2 x 2 overlapping tiles"""
    data.mkdir(parents=True)
    gt = CounterRNG(1, "gt").integers(1000, 60000, (32, 100, 120)).astype(np.uint16)
    starts = ((0, 0, 0), (0, 36, 0), (0, 0, 48), (0, 36, 48))
    tiles = synth.cut_tiles(gt, starts, (32, 64, 72), (PX, PX, PX), None, None)
    for it in range(n):
        for cam in cams:
            csv = synth.write_stitch_tiles(str(data), tiles, iter=it, cam=cam)[1]
    return csv


def stitch(data, csv, **kw):
    args = {
        "dsr": True, "resample_type": "isotropic", "xy_pixel_size": PX, "axis_order": "x,y,z",
        "channel_patterns": ("CamA_ch0",), "primary_ch": "CamA_ch0", "parse_cluster": False,
        "xcorr_downsample": (1, 1, 1), "xy_max_offset": 20, "z_max_offset": 10, **kw,
    }  # fmt: skip
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        SD.stitch_dataset(f"{data}/", str(csv), **args)
    return contradictions(rec)


def spoil(folder):
    """one pair of a registration made wrong: 90 voxels off, the lowest correlation; the others
    correlate as real tiles do (these are cut from one volume: exactly 1, and with no shift that
    is a pair without a measurement)"""
    files = sorted(p for p in os.listdir(folder) if p.startswith("xcorr_tile_"))
    for fn in files:
        a = read_mat(f"{folder}/{fn}")
        rel = np.asarray(a["relative_shift_mat"], dtype=np.float64).reshape(-1, 3).copy()
        xc = np.full((len(rel), 1), 0.95)
        if fn == files[-1]:
            rel[0, 0] += 90
            xc[0] = 0.4
        write_mat(f"{folder}/{fn}", {**a, "relative_shift_mat": rel, "max_xcorr_mat": xc})


def test_a_series_warns_once_and_gives_the_same_files(tmp_path):
    """(T6) primaryFirst: one warning for the primary, none for the volumes that use its
    shifts; the results, the shifts and the stitch information as without the check"""
    data = tmp_path / "right" / "data"
    csv = write_series(data, cams="AB")
    kw = {"channel_patterns": ("CamA_ch0", "CamB_ch0")}
    assert not stitch(data, csv, **kw)
    xd = f"matlab_stitch/xcorr/{NAME}"
    assert not (data / xd / sa.PAIR_CHECK_FILE).exists()
    out = {}
    for mode in ("warn", "none"):
        root = tmp_path / mode / "data"
        csv = write_series(root, cams="AB")
        shutil.copytree(data / xd, root / xd)
        spoil(root / xd)
        found = stitch(root, csv, pair_check=mode, **kw)
        assert len(found) == (1 if mode == "warn" else 0)
        assert (root / xd / sa.PAIR_CHECK_FILE).exists() == (mode == "warn")
        # (a second run: its results are there, nothing is registered)
        assert not stitch(root, csv, pair_check=mode, **kw)
        rt = root / "matlab_stitch"
        names = sorted(p.name for p in rt.iterdir() if p.name.endswith(".zarr"))
        assert len(names) == 4
        info = V.read_stitch_info(f"{rt}/stitchInfo/{NAME}.mat")
        xc = read_mat(f"{rt}/xcorr/{NAME}.mat")
        out[mode] = {n: read_zarr(f"{rt}/{n}") for n in names}, info, xc
    vols, infos, xcs = zip(*(out[m] for m in ("warn", "none")), strict=True)
    for n in vols[0]:
        assert np.array_equal(vols[0][n], vols[1][n])
    assert set(infos[0]) == set(infos[1]) == set(V.STITCH_INFO_VARS)
    for k in ("dxyz_shift", "xyz_orig", "overlap_regions", "overlap_matrix", "pTileSizes"):
        assert np.array_equal(infos[0][k], infos[1][k])
    for k in ("xyz_shift", "dxyz_shift"):
        assert np.asarray(xcs[0][k]).tobytes() == np.asarray(xcs[1][k]).tobytes()
    # (a Python-only option, in no MATLAB file)
    ip = json.dumps(infos[0]["ip"], default=str)
    assert "shiftMethod" in ip and "pairCheck" not in ip
    with open(tmp_path / "warn" / "data" / "matlab_stitch" / "parameters.json") as fh:
        assert "pairCheck" not in fh.read()


def test_the_option_reaches_the_frame(tmp_path, monkeypatch):
    """in the function string only when it is not the frame's default"""
    data = tmp_path / "data"
    csv = write_series(data, 1)
    strings = []
    real = SD.frame_task
    monkeypatch.setattr(SD, "frame_task", lambda f: strings.append(f) or real(f))
    calls = []
    monkeypatch.setattr(V, "stitch_volume", lambda *a, **kw: calls.append(kw))
    for mode in ("warn", "none"):
        stitch(data, csv, pair_check=mode, max_trial_num=1)
        shutil.rmtree(data / "matlab_stitch")
    assert "pairCheck" not in strings[0] and "pair_check" not in calls[0]
    assert strings[1].count("'pairCheck','none'") == 1 and calls[1]["pair_check"] == "none"


def test_the_matlab_name_layer_and_the_command_line_take_it():
    from petakit5d.params import find

    for name in ("XR_matlab_stitching_wrapper", "XR_stitching_frame_zarr_dev_v1"):
        p = find(name).param("pairCheck")
        assert p.python_only and p.py == "pair_check"


# --- cluster mode: the warning of a job reaches the caller ------------------------------------


@pytest.mark.skipif(os.name == "nt", reason="The fake Slurm needs a POSIX shell.")
@pytest.mark.parametrize("mode", ["primaryFirst", "all"])
def test_the_caller_is_warned_of_volumes_registered_in_jobs(tmp_path, fake_slurm, monkeypatch,
                                                            mode):  # fmt: skip
    """the jobs' warnings are in their logs: the run gives one at its end, for the registered
    volumes only, and none with 'none'"""
    from petakit5d.jobs import files as jfiles

    now = [0.0]
    monkeypatch.setattr(jfiles, "_pause", lambda t: now.__setitem__(0, now[0] + t))
    monkeypatch.setattr(jfiles, "_clock", lambda: now[0])
    data = tmp_path / "data"
    csv = write_series(data)
    names = [NAME, NAME.replace("Iter_0000", "Iter_0001")]
    rt = data / "matlab_stitch"
    r = pc.contradicting_pairs(*wrong_square(), VOX)
    for n in names:
        (rt / "xcorr" / n).mkdir(parents=True)
        (rt / "xcorr" / n / sa.PAIR_CHECK_FILE).write_text(json.dumps(r))
    (rt / "stitchInfo").mkdir()
    logs = tmp_path / "logs"
    logs.mkdir()
    for k, opt in enumerate(("warn", "none")):
        for j, n in enumerate(names):
            (rt / f"{n}.zarr").unlink(missing_ok=True)
            fake_slurm.set_job_states(f"{1000 + 2 * k + j}_{j + 1}", ["R"], [rt / f"{n}.zarr"])
        if mode == "primaryFirst":
            (rt / "stitchInfo" / f"{NAME}.mat").unlink(missing_ok=True)
            made = [rt / f"{NAME}.zarr", rt / "stitchInfo" / f"{NAME}.mat"]
            fake_slurm.set_job_states(f"{1000 + 2 * k}_1", ["R"], made)
        found = stitch(data, csv, parse_cluster=True, job_log_dir=str(logs), xcorr_mode=mode,
                       master_compute=False, max_trial_num=1, pair_check=opt)  # fmt: skip
        assert len(found) == (1 if opt == "warn" else 0)
        if found:
            text = str(found[0].message)
            assert NAME in text
            assert (names[1] in text) == (mode == "all")
            assert ("2 volumes have" in text) == (mode == "all")


def wrong_square():
    ij = grid_pairs(2, 2)
    d = np.zeros((4, 3))
    d[1, 0] = 90
    return ij, d, np.array([0.9, 0.5, 0.9, 0.9])


def test_volumes_named_at_the_end_of_a_run_are_limited(tmp_path):
    r = pc.contradicting_pairs(*wrong_square(), VOX)
    folders = []
    for k in range(8):
        folders.append(f"{tmp_path}/v{k}")
        os.mkdir(folders[-1])
        if k:
            with open(f"{folders[-1]}/{sa.PAIR_CHECK_FILE}", "w") as fh:
                json.dump(r, fh)
    with pytest.warns(sa.AssignmentWarning) as rec:
        sa.warn_of_job_pair_checks(folders)
    (w,) = contradictions(rec)
    text = str(w.message)
    assert "7 volumes have" in text and "v1: 1 of 4 matches" in text and "and 2 more" in text
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        sa.warn_of_job_pair_checks(folders[:1])
    assert not rec


@pytest.mark.parametrize(
    "content", [b"{}", b"[]", b"7", b'{"pair_num": 4, "contr', b"\xff\xfe", b"", b"folder"]
)
def test_a_list_of_another_form_at_the_end_of_a_run(tmp_path, capsys, content):
    """is said in one line; the other volumes' still count"""
    r = pc.contradicting_pairs(*wrong_square(), VOX)
    folders = [str(tmp_path / "a"), str(tmp_path / "b")]
    for f in folders:
        os.mkdir(f)
    with open(f"{folders[1]}/{sa.PAIR_CHECK_FILE}", "w") as fh:
        json.dump(r, fh)
    if content == b"folder":
        os.mkdir(f"{folders[0]}/{sa.PAIR_CHECK_FILE}")
    else:
        with open(f"{folders[0]}/{sa.PAIR_CHECK_FILE}", "wb") as fh:
            fh.write(content)
    with pytest.warns(sa.AssignmentWarning) as rec:
        sa.warn_of_job_pair_checks(folders)
    (w,) = contradictions(rec)
    assert str(w.message).startswith("b: 1 of 4")
    said = [v for v in capsys.readouterr().out.splitlines() if "could not be read" in v]
    assert len(said) == 1 and "/a/" in said[0]


# the caller of a cluster run: one warning for each registration its volumes used, wherever and
# whenever it was made, none twice


NEXT = NAME.replace("Iter_0000", "Iter_0001")


@pytest.fixture
def clock(monkeypatch):
    """no real waits; what the run stitches itself gives no jobs of its own (the stand-in for
    Slurm never runs one)"""
    from petakit5d.jobs import files as jfiles

    now = [0.0]
    monkeypatch.setattr(jfiles, "_pause", lambda t: now.__setitem__(0, now[0] + t))
    monkeypatch.setattr(jfiles, "_clock", lambda: now[0])
    real = V.stitch_volume

    def frame(*a, **k):
        return real(*a, **{**k, "parse_cluster": False})

    frame.__pk5d_spec__ = real.__pk5d_spec__
    monkeypatch.setattr(V, "stitch_volume", frame)


def registered(tmp_path, cams="A", **kw):
    """two stitched time points; the first one's registration has a contradiction and its list"""
    data = tmp_path / "data"
    csv = write_series(data, cams=cams)
    rt = data / "matlab_stitch"
    stitch(data, csv, **kw)
    again(rt, NAME)
    spoil(rt / "xcorr" / NAME)
    assert len(stitch(data, csv, **kw)) == 1
    assert (rt / "xcorr" / NAME / sa.PAIR_CHECK_FILE).exists()
    return data, csv, rt


def again(rt, name, info=False):
    """a volume to register and stitch again (``info``: its stitch information file goes too)"""
    shutil.rmtree(rt / f"{name}.zarr")
    os.remove(rt / "xcorr" / f"{name}.mat")
    if info:
        os.remove(rt / "stitchInfo" / f"{name}.mat")


def on_cluster(tmp_path, data, csv, **kw):
    logs = tmp_path / "logs"
    logs.mkdir(exist_ok=True)
    kw = {"master_compute": False, "max_trial_num": 1, **kw}
    return stitch(data, csv, parse_cluster=True, job_log_dir=str(logs), **kw)


def test_a_job_that_registers_and_fails_then_this_process(tmp_path, fake_slurm, clock):
    """the volume is made here from the job's registration, whose warning is in its log"""
    data, csv, rt = registered(tmp_path)
    for n in (NAME, NEXT):
        shutil.rmtree(rt / f"{n}.zarr")
    fake_slurm.set_job_states("1000_1", ["R", "done"])
    found = on_cluster(tmp_path, data, csv, xcorr_mode="all", master_compute=True, max_trial_num=3)
    assert (rt / f"{NAME}.zarr").exists() and fake_slurm.call_count("sbatch") >= 1
    assert len(found) == 1


def test_a_run_goes_on_with_the_primary_of_an_earlier_one(tmp_path, fake_slurm, clock):
    """that run ended before it could repeat the warning of its job"""
    data, csv, rt = registered(tmp_path)
    shutil.rmtree(rt / f"{NEXT}.zarr")
    fake_slurm.set_job_states("1000_2", ["R", "done"], [rt / f"{NEXT}.zarr"])
    found = on_cluster(tmp_path, data, csv)
    assert len(found) == 1 and NAME in str(found[0].message)


def test_a_list_does_not_outlive_its_registration(tmp_path, fake_slurm, clock):
    """registered again without the pair and without the check: no warning later"""
    data, csv, rt = registered(tmp_path)
    again(rt, NAME, info=True)
    assert not stitch(data, csv, pair_check="none", xcorr_thresh=0.41)
    assert not (rt / "xcorr" / NAME / sa.PAIR_CHECK_FILE).exists()
    shutil.rmtree(rt / f"{NAME}.zarr")
    os.remove(rt / "stitchInfo" / f"{NAME}.mat")
    made = [rt / f"{NAME}.zarr", rt / "stitchInfo" / f"{NAME}.mat"]
    fake_slurm.set_job_states("1000_1", ["R", "done"], made)
    assert not on_cluster(tmp_path, data, csv, xcorr_thresh=0.41)


@pytest.mark.parametrize("broken", ["list", "report"])
def test_an_error_at_the_end_does_not_fail_the_run(tmp_path, fake_slurm, clock, monkeypatch,
                                                   capsys, broken):  # fmt: skip
    data, csv, rt = registered(tmp_path)
    shutil.rmtree(rt / f"{NAME}.zarr")
    os.remove(rt / "stitchInfo" / f"{NAME}.mat")
    if broken == "list":
        (rt / "xcorr" / NAME / sa.PAIR_CHECK_FILE).write_text("{}")
    else:
        monkeypatch.setattr(SD._Loop, "_registrations", lambda self: 1 / 0)
    made = [rt / f"{NAME}.zarr", rt / "stitchInfo" / f"{NAME}.mat"]
    fake_slurm.set_job_states("1000_1", ["R", "done"], made)
    assert not on_cluster(tmp_path, data, csv)
    out = capsys.readouterr().out
    assert ("could not be read" if broken == "list" else "were not read: ZeroDivision") in out


def test_a_volume_registered_here_is_not_named_twice(tmp_path, fake_slurm, clock):
    """the primary by the calling process, the other time point by a job"""
    data, csv, rt = registered(tmp_path)
    again(rt, NAME, info=True)
    shutil.rmtree(rt / f"{NEXT}.zarr")
    fake_slurm.set_job_states("1000_2", ["R", "done"], [rt / f"{NEXT}.zarr"])
    found = on_cluster(tmp_path, data, csv, master_compute=True, max_trial_num=3)
    assert len(found) == 1 and str(found[0].message).startswith(f"{NAME}: 1 of 4")


def test_primary_names_the_primaries_registrations_only(tmp_path, fake_slurm, clock):
    """mode 'primary': a secondary's volume takes its time point's primary; a list in its own
    folder (of a run with 'all') is not looked at"""
    kw = {"xcorr_mode": "primary", "channel_patterns": ("CamA_ch0", "CamB_ch0")}
    data, csv, rt = registered(tmp_path, cams="AB", **kw)
    second = NAME.replace("CamA", "CamB")
    (rt / "xcorr" / second).mkdir()
    shutil.copy(rt / "xcorr" / NAME / sa.PAIR_CHECK_FILE, rt / "xcorr" / second)
    # (the volumes in MATLAB's order: time points, then cameras)
    shutil.rmtree(rt / f"{second}.zarr")
    fake_slurm.set_job_states("1000_3", ["R", "done"], [rt / f"{second}.zarr"])
    found = on_cluster(tmp_path, data, csv, **kw)
    assert (rt / f"{second}.zarr").exists()
    assert len(found) == 1 and str(found[0].message).startswith(f"{NAME}: 1 of 4")


@pytest.mark.parametrize(
    "mode, cams, want",
    [
        ("primaryFirst", True, [(0, 0, 0, 0, 0)]),
        ("all", True, [(0, 0, 1, 0, 0), (1, 1, 1, 0, 1), (1, 0, 1, 2, 1)]),
        ("primary", True, [(0, 0, 1, 0, 0), (1, 0, 1, 0, 1)]),
        ("primary", False, [(0, 0, 1, 0, 0), (1, 0, 0, 0, 1)]),
        ("stitchInfo", True, []),
    ],
)
def test_the_volumes_whose_registrations_are_used(mode, cams, want):
    """time point, camera, stack, channel, z layer; here the primary has no first z layer"""
    tried = [(0, 0, 1, 0, 0), (1, 1, 1, 0, 1), (1, 0, 1, 2, 1)]
    trials = np.zeros((2, 2, 2, 3, 2), dtype=int)
    for t in tried:
        trials[t] = 1
    loop = SimpleNamespace(
        trials=trials,
        dims=trials.shape,
        info=SimpleNamespace(xcorr_mode=mode, specify_cam=cams),
        _own_names=lambda t: None if t[4] == 0 else ("info", "result"),
    )
    assert sorted(SD._Loop._registrations(loop)) == sorted(want)


def test_the_matlab_name_layer_takes_the_option(tmp_path):
    from petakit5d import matlab

    data = tmp_path / "data"
    csv = write_series(data, 1)
    kw = {
        "DSR": True, "resampleType": "isotropic", "xyPixelSize": PX, "axisOrder": "x,y,z",
        "channelPatterns": ["CamA_ch0"], "primaryCh": "CamA_ch0", "parseCluster": False,
        "xcorrDownsample": [1, 1, 1], "xyMaxOffset": 20, "zMaxOffset": 10,
    }  # fmt: skip
    matlab.XR_matlab_stitching_wrapper(f"{data}/", str(csv), pairCheck="none", **kw)
    assert (data / "matlab_stitch" / f"{NAME}.zarr").exists()
    with pytest.raises(pc.PairCheckError):
        matlab.XR_matlab_stitching_wrapper(f"{data}/", str(csv), pairCheck="drop", **kw)
