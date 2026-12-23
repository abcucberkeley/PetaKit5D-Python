"""The stitching's check of the measured tile matches against each other (Python-only: MATLAB's
shift assignment never looks at how well the pairs fit together; parity row ST5).

The shift assignment solves the least squares of the pairs above the correlation threshold. One
wrong match among them moves tiles, and with 'primaryFirst' it moves them in every time point.
``contradicting_pairs`` finds the pairs that contradict the others, from the pairs' shifts and
correlations alone:

- A pair's **misfit** is the distance (in xy pixels) between its measured shift and the shift the
  least squares of all other pairs give (leave one out, by the leverage; equal weights). A pair
  that alone holds two parts of the tiles together has none and is never named.
- The limit of each axis is ``LIMIT_PX`` or, if larger, ``LIMIT_STEPS`` of the registration's
  steps along it (the voxel size times ``xcorr_downsample``): with thick planes or coarse
  registration good matches differ by more. An axis with a larger limit counts less in the same
  ratio, so that one limit holds for the misfits.
- Pairs the registration could not measure (too little data in the overlap: it gives no shift
  and correlation 1) are not part of the check.
- While the largest misfit is above the limit: among the pairs with at least ``NEAR`` of it
  that hang together with it through shared tiles (an error spreads over the loops it is in), the
  one with the lowest correlation is the suspect. It is left out and the rest solved again.
- A suspect is **clear** if it has such rivals and each correlates better by ``CLEAR_MARGIN`` or
  more. With rivals and not clear, the numbers don't tell which of them is wrong; without rivals,
  no other pair comes near its misfit.

A contradiction need not be a false match: a sample that moves between two tiles gives the same
picture. So the assignment only warns (``pair_check='warn'``) and keeps its results; tiles are
not moved and pairs not left out there. No I/O in this module: ``assignment`` calls it and stores
the list, and goes on whatever fails here.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["MODES", "PairCheckError", "check_mode", "contradicting_pairs", "describe"]

# pair_check's values
MODES = ("warn", "none")
WARNING_ID = "petakit5d:stitch:contradictingPairs"
# the largest misfit that is not a contradiction: xy pixels, or registration steps if more
LIMIT_PX = 40.0
LIMIT_STEPS = 8.0
# the rivals of the worst pair have at least this part of its misfit
NEAR = 0.75
# a clear suspect correlates less than each rival by this much
CLEAR_MARGIN = 0.1
# connected tiles above this number are not checked (n x n matrices: up to 0.6 GB)
MAX_TILES = 4000
# pairs named in the warning
MAX_LINES = 5
# the matrix is made anew after this many pairs left out (its updates round)
_REFRESH = 64


class PairCheckError(ValueError):
    """An unknown ``pair_check``; ``identifier`` is the port's own."""

    identifier = "petakit5d:stitch:badPairCheck"


def check_mode(pair_check: Any) -> str:
    """``pair_check`` if it is one of ``MODES``, else an error"""
    if not isinstance(pair_check, str) or pair_check not in MODES:
        raise PairCheckError(f"pair_check must be 'warn' or 'none', got {pair_check!r}")
    return pair_check


def _components(i: np.ndarray, j: np.ndarray, n: int) -> np.ndarray:
    """each tile's connected part"""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    ij = np.asarray(i).astype(np.int32), np.asarray(j).astype(np.int32)  # (tiles: they fit)
    g = sp.coo_array((np.ones(i.size), ij), shape=(n, n))
    return connected_components(g, directed=False)[1]


def _inverse(i: np.ndarray, j: np.ndarray, n: int) -> np.ndarray:
    """the inverse of the connected pairs' normal matrix with tile 0 held at 0"""
    a = np.zeros((n, n))
    np.add.at(a, (i, i), 1.0)
    np.add.at(a, (j, j), 1.0)
    np.add.at(a, (i, j), -1.0)
    np.add.at(a, (j, i), -1.0)
    out = np.zeros((n, n))
    out[1:, 1:] = np.linalg.inv(a[1:, 1:])
    return out


def _solve(inv: np.ndarray, i: np.ndarray, j: np.ndarray, d: np.ndarray) -> np.ndarray:
    """the tiles' positions: the least squares of ``x[j] - x[i] = d``"""
    b = np.zeros((inv.shape[0], d.shape[1]))
    np.add.at(b, j, d)
    np.subtract.at(b, i, d)
    return inv @ b


def _chain(p: int, high: np.ndarray, i: np.ndarray, j: np.ndarray) -> list[int]:
    """the pairs of ``high`` that hang together with pair ``p`` through shared tiles"""
    tiles, got, rest = {int(i[p]), int(j[p])}, [p], [int(v) for v in high if v != p]
    while True:
        new = [v for v in rest if int(i[v]) in tiles or int(j[v]) in tiles]
        if not new:
            return sorted(got)
        got += new
        rest = [v for v in rest if v not in new]
        tiles.update(int(t) for v in new for t in (i[v], j[v]))


def _check_part(i, j, d, c, n: int, scale, weight, limit: float) -> list[dict[str, Any]]:
    """the suspects among the pairs of one connected part (tiles 0 to n - 1), by pair index;
    ``scale``: xy pixels per voxel, ``weight``: the same with the axes' limits made ``limit``"""
    from petakit5d.matlabcompat.stats import median

    keep = np.arange(i.size)
    inv = _inverse(i, j, n)
    x = _solve(inv, i, j, d)
    out: list[dict[str, Any]] = []
    while True:
        a, b = i[keep], j[keep]
        h = inv[a, a] + inv[b, b] - 2 * inv[a, b]
        res = d[keep] - (x[b] - x[a])
        free = h < 1 - 1e-6
        misfit = np.zeros(keep.size)
        misfit[free] = np.linalg.norm(res[free] * weight, axis=1) / (1 - h[free])
        if misfit.max(initial=0.0) <= limit:
            return out
        # (pairs in a row have equal misfits: the lowest correlation, whatever the rounding)
        top = np.flatnonzero(misfit >= misfit.max() * (1 - 1e-9))
        p = int(top[np.argmin(c[keep[top]])])
        chain = _chain(p, np.flatnonzero(misfit >= NEAR * misfit[p]), a, b)
        q = min(chain, key=lambda v: c[keep[v]])
        k = keep[q]
        rivals = [int(keep[v]) for v in chain if v != q]
        # the solution without the pair, from this one (the pair's own row taken out)
        u = inv[:, i[k]] - inv[:, j[k]]
        step = np.outer(u, res[q] / (1 - h[q]))
        moved = (step - median(step, axis=0)) * scale
        out.append({
            "pair": int(k),
            "misfit": float(np.linalg.norm(res[q] * scale) / (1 - h[q])),
            "over": float(misfit[q] / limit),
            "predicted": d[k] - res[q] / (1 - h[q]),
            "rivals": rivals,
            "clear": bool(rivals and min(c[v] for v in rivals) - c[k] >= CLEAR_MARGIN),
            "moves": float(np.linalg.norm(moved, axis=1).max()),
        })  # fmt: skip
        keep = np.delete(keep, q)
        if len(out) % _REFRESH == 0:
            inv = _inverse(i[keep], j[keep], n)
            x = _solve(inv, i[keep], j[keep], d[keep])
        else:
            x = x + step
            inv += np.outer(u, u / (1 - h[q]))


def contradicting_pairs(
    pairs, shifts, xcorr, voxel_sizes, *, steps=(1, 1, 1), limit: float = LIMIT_PX
) -> dict[str, Any]:
    """The pairs that contradict the others (the rule in the module's docstring).

    ``pairs`` ``(p, 2)`` tile numbers from 0, ``shifts`` ``(p, 3)`` the second tile's shift
    against the first's (x, y, z voxels), ``xcorr`` ``(p,)`` their correlations, ``voxel_sizes``
    x, y, z, ``steps`` the registration's steps (x, y, z voxels: its downsampling). Returns plain
    values: ``pair_num`` (the pairs checked), ``unmeasured_pair_num`` (pairs without a
    measurement), ``unchecked_pair_num`` (those of parts above ``MAX_TILES`` tiles),
    ``limit_px`` (along x, y, z) and ``contradicting_pairs``, the farthest above the limit
    first, each with ``tiles``, ``xcorr``, ``misfit_px``, ``over_limit`` (the misfit in units of
    the limit, each axis by its own: above 1), ``clear``,
    ``shift_xyz``, ``predicted_shift_xyz`` (what the others give), ``moves_px`` (how far a tile
    moves in the least squares without the pair) and ``rivals`` (their ``tiles`` and
    ``xcorr``)."""
    ij = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    d = np.asarray(shifts, dtype=np.float64).reshape(-1, 3)
    c = np.asarray(xcorr, dtype=np.float64).ravel()
    vs = np.asarray(voxel_sizes, dtype=np.float64).ravel()
    scale = vs / vs[0]
    limits = np.maximum(limit, LIMIT_STEPS * np.asarray(steps, dtype=np.float64) * scale)
    weight = scale * (limit / limits)
    # (registration's `_no_shift`: no shift and correlation 1)
    unmeasured = (c == 1) & np.all(d == 0, axis=1)
    ok = np.all(np.isfinite(d), axis=1) & (ij[:, 0] != ij[:, 1]) & ~unmeasured
    ij, d, c = ij[ok], d[ok], c[ok]
    # (a correlation that is not a number is the least trusted)
    rank = np.where(np.isfinite(c), c, -2.0)
    found: list[dict[str, Any]] = []
    unchecked = 0
    if ij.size:
        part = _components(ij[:, 0], ij[:, 1], int(ij.max()) + 1)[ij[:, 0]]
        for g in np.unique(part):
            k = np.flatnonzero(part == g)
            tiles, local = np.unique(ij[k], return_inverse=True)
            if tiles.size > MAX_TILES:
                unchecked += k.size
                continue
            # (a tree has no pair that others can contradict)
            if k.size < tiles.size:
                continue
            i, j = local.reshape(-1, 2).T
            for s in _check_part(i, j, d[k], rank[k], tiles.size, scale, weight, float(limit)):
                found.append({**s, "pair": int(k[s["pair"]]),
                              "rivals": [int(k[v]) for v in s["rivals"]]})  # fmt: skip
    found.sort(key=lambda s: -s["over"])

    def corr(v: int) -> float | None:
        return round(float(c[v]), 4) if np.isfinite(c[v]) else None

    return {
        "pair_num": int(len(ij) - unchecked),
        "unmeasured_pair_num": int(np.count_nonzero(unmeasured)),
        "unchecked_pair_num": int(unchecked),
        "limit_px": [round(float(v), 2) for v in limits],
        "contradicting_pairs": [
            {
                "tiles": ij[s["pair"]].tolist(),
                "xcorr": corr(s["pair"]),
                "misfit_px": round(s["misfit"], 2),
                "over_limit": round(s["over"], 3),
                "clear": s["clear"],
                "shift_xyz": d[s["pair"]].tolist(),
                "predicted_shift_xyz": [round(float(v), 2) for v in s["predicted"]],
                "moves_px": round(s["moves"], 2),
                "rivals": [{"tiles": ij[v].tolist(), "xcorr": corr(v)} for v in s["rivals"]],
            }
            for s in found
        ],
    }


def _index(t) -> str:
    return "(" + ", ".join(f"{v:g}" for v in t) + ")"


def _voxels(v) -> str:
    return "(" + ", ".join(f"{round(x) + 0:d}" for x in v) + ")"


def limit_text(limit_px) -> str:
    """the limit of the axes as text: one number if they have the same"""
    x, y, z = limit_px
    if x == y == z:
        return f"{x:g} px"
    return f"the limit ({x:.0f}, {y:.0f}, {z:.0f} px along x, y, z)"


def describe(name: str, result: dict[str, Any], where: str = "") -> str:
    """The warning's text for a volume: the number of contradicting pairs and the worst
    ``MAX_LINES``, by the tiles' indices (``tile_idx`` of each pair, else their numbers);
    ``where``: the file with all of them."""
    found = result["contradicting_pairs"]
    k = len(found)
    idx = "index x, y, z" if all("tile_idx" in s for s in found) else "numbers from 0"
    if any(len(t) > 3 for s in found for t in s.get("tile_idx", ())):
        idx += ", location"
    lines = [
        f"{name}: {k} of {result['pair_num']} measured tile matches contradict"
        f"{'s' if k == 1 else ''} the others by more than {limit_text(result['limit_px'])}: a "
        "wrong match, which misplaces tiles, or a sample that moved between the tiles, which "
        f"looks the same here. Check the stitched volume at these tiles ({idx}; shifts in voxels):"
    ]
    for s in found[:MAX_LINES]:
        a, b = s.get("tile_idx", s["tiles"])
        a, b = (_index(a), _index(b)) if isinstance(a, list) else (str(a), str(b))
        xc = "none" if s["xcorr"] is None else f"{s['xcorr']:.2f}"
        lines.append(
            f"  {a} and {b}: correlation {xc}, off by {s['misfit_px']:.0f} px, shift x, y, z "
            f"{_voxels(s['shift_xyz'])}, by the others {_voxels(s['predicted_shift_xyz'])}; "
            f"it moves tiles by up to {s['moves_px']:.0f} px"
            + (
                "; or a neighboring match is the wrong one"
                if s["rivals"] and not s["clear"]
                else ""
            )
        )
    more = f"{k - MAX_LINES} more; all" if k > MAX_LINES else "Details"
    if where:
        lines.append(f"  {more} in {where}")
    elif k > MAX_LINES:
        lines.append(f"  and {k - MAX_LINES} more")
    lines.append("  The result is as without this check (pair_check='none' turns it off).")
    return "\n".join(lines)
