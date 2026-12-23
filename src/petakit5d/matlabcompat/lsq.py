"""MATLAB's ``stitch_assignment_lsqlin`` (the solver of the grid, global and group shift
assignment since d67e1b7) and ``lsqlin`` with its default (interior-point) algorithm: the minimum of
``||C x - d||^2`` subject to ``A x <= b`` and ``Aeq x = beq``, whose rows are weighted differences
of the shifts of two tiles.

``assignment(C, d, A, b, Aeq, beq)`` is ``stitch_assignment_lsqlin``, step by step:

1. Groups: of the rows of C and Aeq (objective groups: their offsets are free in the objective)
   and of all rows (lineality groups: a constant added to one changes nothing), numbered by their
   first tile.
2. Without rows in C (every pair below the correlation threshold), the stage positions (x = 0).
   Without rows in Aeq, the least squares of C (the first tile of each objective group fixed),
   the groups placed (3.), kept if every bound holds to 1e-9 (1 + max|b|).
3. Placement: the offsets of the objective groups (the group of each lineality group's first
   tile held) with the least sum of squares of the rows of A between groups, unconstrained, or
   within those rows' bounds where the unconstrained offsets break one. So a free tile gets the
   mean of its neighbors' shifts, a free group the mean over its pairs of the neighbor's shift
   less its own tile's.
4. Otherwise (equalities, a broken bound, or no offsets within the bounds): the exact optimum of
   the whole problem (the first tile of each lineality group fixed), then 3. again. MATLAB solves
   it with lsqlin refined on its active set, here an interior-point method refined the same way:
   the optimum's values within each objective group are unique, and 3. sets the offsets.
5. Mean zero in each lineality group. The callers round with ``round(x + 1e-9)``
   (``ROUND_OFFSET``) and subtract tile 1's value.

Both solve the same linear systems (MATLAB's sparse Cholesky and SuperLU here differ in the last
bits), so the rounded shifts can differ only for a value within about 1e-12 of a rounding
boundary, ``k + 0.5 - 1e-9`` (``near_round_boundary``).

``lsqlin``/``solve`` give MATLAB's ``lsqlin`` itself: the same exact optimum and member (rows of
differences; other rows by dense null spaces, small problems), with flags for where MATLAB's own
lsqlin differs, as it ends where its iterations stop: values near a half integer (its dense solver
drifts from mean zero by rounding noise that changes with the thread count) and values its path
decides (``free``: objective groups other than the largest of a lineality group).

``free_group_offsets`` is the group method's step 3 (``place_free_groups``).

Results never depend on the thread count (sparse LU and sparse products only). Systems of up to
``SMALL`` variables run SciPy's sparse kernels and SuperLU on the matrices' arrays without SciPy's
matrix objects (``_Lean``): the same operations in the same order, so the same bits, without the
objects' overhead, which is most of a small solve's time.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np

from petakit5d.core.forks import renew_in_child

__all__ = [
    "assignment",
    "free_group_offsets",
    "lsqlin",
    "solve",
    "LsqlinResult",
    "LsqlinError",
    "near_half_integer",
    "near_round_boundary",
    "ROUND_OFFSET",
    "ROUND_TOL",
    "HALF_TOL",
    "HALF_REL",
    "FREE_TOL",
]

# the callers round with round(x + ROUND_OFFSET), so that ties of the problem (exact shifts on
# half integers) round alike; the boundary moves to k + 0.5 - ROUND_OFFSET, and a value within
# ROUND_TOL of it is flagged (MATLAB's solution and this one agree to about 1e-12)
ROUND_OFFSET = 1e-9
ROUND_TOL = 1e-10

# for MATLAB's plain lsqlin: values within this of a half integer are flagged, by form of its
# solver: the sparse solution agrees to about 3e-5 once its mean is removed; the dense one drifts
# from mean zero by rounding noise that changes with MATLAB's thread count (up to 0.017 on
# generated grids, 0.065 on the demo datasets, 0.19 with weights 0.01), so the window is the larger
# of HALF_TOL and HALF_REL times the largest |x| of the lineality group
HALF_TOL = {"dense": 0.02, "sparse": 0.005}
HALF_REL = {"dense": 1e-3, "sparse": 0.0}
# how far MATLAB's plain lsqlin leaves free values from ours (a few voxels); mean zero passes their
# mean on to the other values of their group
FREE_TOL = 2.0

_TOL = 1e-10  # interior-point stopping tolerance (relative); the active set's solve does the rest
_MAXIT = 200


class LsqlinError(ValueError):
    """An error of the inputs, or a problem without a feasible point; ``identifier`` is MATLAB's
    error id where MATLAB raises one."""

    def __init__(self, message: str, identifier: str = ""):
        super().__init__(message)
        self.identifier = identifier


@dataclass
class LsqlinResult:
    """``solve``'s solution and where MATLAB's plain lsqlin can differ from it.

    ``x``: the solution (``assignment``'s for rows of differences). ``free``: values in an
    objective group other than the largest of their lineality group (MATLAB's lsqlin leaves them
    where its iterations stop), and, for the sparse form, every value when there is more than one
    lineality direction (its offsets per group are arbitrary). ``near_half``: values within
    ``tol`` of a half integer; ``tol`` is the window of the value's lineality group (the larger of
    ``half_tol`` and ``HALF_REL[form]`` times the group's largest |x|), widened where the group has
    free values (the window times the group's size over its main part's, plus ``FREE_TOL`` times
    its free values over its main part's). ``active``: rows of ``A`` that hold with equality.
    ``groups``: the lineality group of each variable (0-based, numbered by first variable).
    ``iterations``: interior-point iterations (0 when none was needed)."""

    x: np.ndarray
    near_half: np.ndarray
    free: np.ndarray
    active: np.ndarray
    groups: np.ndarray
    iterations: int = 0
    form: str = "dense"
    tol: np.ndarray = field(default_factory=lambda: np.zeros(0))
    info: dict = field(default_factory=dict)


def assignment(C, d, A=None, b=None, Aeq=None, beq=None, *, info=None) -> np.ndarray:
    """``x = stitch_assignment_lsqlin(C, d, A, b, Aeq, beq)`` (see the module): float64 (n,).
    ``d``, ``b`` and ``beq`` may have columns, one system each, as the callers' three axes (which
    share C, A and Aeq): x has as many, each column bit for bit what a call with that column gives,
    and the work on the matrices is shared. A dict ``info`` receives how it was solved (a list per
    column with columns): ``path`` (``'stage'``: no rows in C; ``'ls'``: the least squares of C;
    ``'fallback'``: the whole problem; ``'empty'``: no variables), ``bounded`` (a bound held the
    last placement of the groups) and ``iterations`` (interior-point iterations)."""
    S, x = _solved(C, d, A, b, Aeq, beq)
    if info is not None:
        for key in ("path", "bounded", "iterations"):
            v = getattr(S, key)
            info[key] = v if S.columns else v[0]
    return x if S.columns else x[:, 0]


def _solved(C, d, A, b, Aeq, beq):
    """(the system, stitch_assignment_lsqlin's x of each column). A small system whose fast path
    raises anything but the problem's own LsqlinError is solved again on SciPy's objects; if that
    succeeds, the fault was the fast path's and it is off for the rest of the process; if it
    raises too (a singular system: SciPy's own error), that error goes to the caller and the fast
    path stays on"""
    S = _System(C, d, A, b, Aeq, beq)
    if S.n == 0:
        return S, np.zeros((0, S.k))
    if not isinstance(S.C, _Lean) or getattr(_FORCE, "lean", None) is not None:
        return S, _assign(S)  # (the self-check's own systems: their errors go to it)
    try:
        return S, _assign(S)
    except LsqlinError:
        raise
    except Exception as e:  # a private SciPy routine that changed, or the problem's own error
        err = e
    _FORCE.lean = False
    try:
        S = _System(C, d, A, b, Aeq, beq)
        x = _assign(S)
    finally:
        _FORCE.lean = None
    _fast_off(f"the fast path raised {type(err).__name__}: {err}")
    return S, x


def near_round_boundary(x, tol: float = ROUND_TOL) -> np.ndarray:
    """True where ``round(x + ROUND_OFFSET)`` is within ``tol`` of changing (``x`` within ``tol``
    of ``k + 0.5 - ROUND_OFFSET``)."""
    y = np.asarray(x, dtype=np.float64) + ROUND_OFFSET
    return np.abs(y - np.floor(y) - 0.5) < tol


def lsqlin(C, d, A=None, b=None, Aeq=None, beq=None) -> np.ndarray:
    """``x = lsqlin(C, d, A, b, Aeq, beq)``: see the module. A SciPy sparse ``C`` is MATLAB's
    sparse ``C`` (its sparse solver); the solution is the same member either way."""
    return solve(C, d, A, b, Aeq, beq).x


def solve(C, d, A=None, b=None, Aeq=None, beq=None, *, form=None, half_tol=None) -> LsqlinResult:
    """The solution with its flags. ``form`` is ``'dense'`` or ``'sparse'`` (default: sparse if
    ``C`` is a SciPy sparse matrix, as MATLAB chooses); ``half_tol`` defaults to
    ``HALF_TOL[form]``."""
    import scipy.sparse as sp

    if form is None:
        form = "sparse" if sp.issparse(C) else "dense"
    if form not in HALF_TOL:
        raise ValueError(f"form must be 'dense' or 'sparse', not {form!r}")
    if half_tol is None:
        half_tol = HALF_TOL[form]
    P = _Problem(C, d, A, b, Aeq, beq)
    it = 0
    sup = None
    extra = np.zeros(P.n, bool)
    if P.p == 0 and P.q == 0:
        x = _unconstrained(P)
    elif P.structured:
        S, x = _solved(P.C, P.d, P.A, P.b, P.Aeq, P.beq)
        x = x[:, 0]
        sup, it = S.grp, S.iterations[0]
    else:
        x, extra, it = _solve_generic(P)
    tol0 = 1e-9 * (1.0 + np.abs(P.b).max(initial=0.0))
    active = (P.b - P.A @ x) <= tol0
    free, tol = _flags(P, x, sup, form, half_tol)
    free |= extra
    return LsqlinResult(
        x,
        near_half_integer(x, tol),
        free,
        active,
        P.lineality,
        it,
        form,
        tol,
        {"structured": P.structured},
    )


def _flags(P, x, sup, form, half_tol):
    """free values (outside the main objective group of their lineality group, or all for the
    sparse form with several lineality directions) and the rounding window of each value: the
    group's (the larger of ``half_tol`` and HALF_REL times its largest |x|) scaled to its main
    part, plus FREE_TOL times its share of free values"""
    n = P.n
    lab = P.lineality
    free = np.zeros(n, bool)
    tol = np.full(n, float(half_tol))
    for g in range(lab.max() + 1):
        m = lab == g
        base = max(float(half_tol), HALF_REL[form] * float(np.abs(x[m]).max()))
        tol[m] = base
        if sup is None:
            continue
        vals, cnt = np.unique(sup[m], return_counts=True)
        if vals.size < 2:
            continue
        main = vals[np.argmax(cnt)]  # the largest; ties to the one of the lowest variable
        nm = int(cnt.max())
        nf = int(m.sum()) - nm
        free[m & (sup != main)] = True
        tol[m] = base * m.sum() / nm + FREE_TOL * nf / nm
    if form == "sparse" and P.ndirections > 1:
        free[:] = True
    return free, tol


def near_half_integer(x, tol: float) -> np.ndarray:
    """True where ``x`` lies within ``tol`` of a half integer (``k + 0.5``)."""
    x = np.asarray(x, dtype=np.float64)
    return np.abs(x - np.floor(x) - 0.5) < tol


# ------------------------------------------------------------------------------------------------
# stitch_assignment_lsqlin
# ------------------------------------------------------------------------------------------------


class _System:
    """the system as stitch_assignment_lsqlin takes it: n is the most columns of C, A and Aeq (a
    matrix without rows takes n); each row with entries has exactly two. The right-hand sides are
    columns (D, B, BEQ: one system each), with the tolerance of each (``tol``)."""

    def __init__(self, C, d, A, b, Aeq, beq):
        import scipy.sparse as sp

        names = ("C", "A", "Aeq")
        given = (C, A, Aeq)
        mats = [None if M is None else _ready(M) for M in given]
        mats = [
            R if R is not None or M is None else _csr(M, None, nm)
            for M, R, nm in zip(given, mats, names, strict=True)
        ]
        n = max(0 if M is None else M.shape[1] for M in mats)
        lean = _lean_for(n)
        for i, name in enumerate(names):
            if mats[i] is None or mats[i].shape[1] != n:
                if mats[i] is not None and mats[i].shape[0]:
                    raise LsqlinError(f"{name} must have {n} columns")
                mats[i] = _Lean.empty("csr", (0, n)) if lean else sp.csr_array((0, n))
        if lean:
            mats = [M if isinstance(M, _Lean) else _as_lean(M) for M in mats]
        else:
            # what _csr makes of the matrices _ready took as they are
            mats = [
                _csr(M, None, nm) if M is G else M
                for M, G, nm in zip(mats, given, names, strict=True)
            ]
        self.C, self.A, self.Aeq = mats
        self.n = n
        k = max([np.shape(v)[1] for v in (d, b, beq) if v is not None and np.ndim(v) == 2] + [1])
        self.k, self.columns = k, k > 1
        self.D = _rhs(d, self.C.shape[0], k, "d")
        self.B = _rhs(b, self.A.shape[0], k, "b")
        self.BEQ = _rhs(beq, self.Aeq.shape[0], k, "beq")
        self.iterations = [0] * k
        self.path = ["empty"] * k
        self.bounded = [False] * k
        if n == 0:
            return
        self.ec, _ = _row_ends(self.C)
        self.ea, self.ra = _row_ends(self.A)
        self.ee, _ = _row_ends(self.Aeq)
        self.grp = _labels(n, np.concatenate([self.ec, self.ee]))
        self.lin = _labels(n, np.concatenate([self.ec, self.ea, self.ee]))
        self.tol = 1e-9 * (1.0 + np.abs(self.B).max(axis=0, initial=0.0))
        self._place = False

    def placement(self):
        """place_groups' matrices, shared by the columns: (rows of A between objective groups, G,
        the factorization of G' G, G' G, the groups that move, the number of groups), or None if
        there is nothing to place"""
        if self._place is not False:
            return self._place
        grp = self.grp
        cross = grp[self.ea[:, 0]] != grp[self.ea[:, 1]]
        kg = int(grp.max()) + 1
        mov = np.ones(kg, bool)
        mov[grp[_first_members(self.lin)]] = False
        self._place = None
        if cross.any() and mov.any():
            rows = self.ra[cross]
            Pm = _group_matrix(self.n, grp, kg, self.A)
            G = (self.A[rows] @ Pm[:, np.nonzero(mov)[0]]).tocsr()
            H = (G.T @ G).tocsc()
            self._place = (rows, G, _splu(H), H, mov, kg)
        return self._place


def _rhs(v, m, k, name):
    """a right-hand side as (m, k): a vector (or one column) for every column"""
    v = np.zeros((0, 1)) if v is None else np.asarray(v, dtype=np.float64)
    if v.ndim < 2:
        v = v.reshape(-1, 1)
    if v.size == 0 and m == 0:
        return np.zeros((0, k))
    if v.ndim != 2 or v.shape[0] != m or v.shape[1] not in (1, k):
        raise LsqlinError(f"{name} must have {m} rows and 1 or {k} columns")
    return np.repeat(v, k, axis=1) if v.shape[1] != k else v.copy()


def _row_ends(M):
    """the two columns (ascending) of each row with entries, and those rows' indices; a row of one
    or of more than two entries is MATLAB's error"""
    ip = M.indptr
    nnz = ip[1:] - ip[:-1]
    two = nnz == 2
    if two.all():
        # (the usual case: the columns of row i at 2 i and 2 i + 1, ascending: M is canonical)
        m = two.size
        return M.indices[: 2 * m].reshape(m, 2).astype(np.int64), np.arange(m, dtype=np.int64)
    if not (two | (nnz == 0)).all():
        raise LsqlinError(
            "Each row must be a difference of the shifts of two tiles.",
            "stitch_assignment_lsqlin:rowError",
        )
    r = np.flatnonzero(two)
    st = ip[r]
    c0, c1 = M.indices[st], M.indices[st + 1]
    ends = np.empty((r.size, 2), np.int64)
    np.minimum(c0, c1, out=ends[:, 0])
    np.maximum(c0, c1, out=ends[:, 1])
    return ends, r.astype(np.int64)


def _first_members(lab):
    """the first (lowest) index of each group, in order of the groups (numbered in order of their
    first member, as ``_labels`` numbers them: where a label exceeds all before it)"""
    new = np.empty(lab.size, bool)
    new[:1] = True
    np.greater(lab[1:], np.maximum.accumulate(lab)[:-1], out=new[1:])
    return np.flatnonzero(new)


def _assign(S):
    """stitch_assignment_lsqlin for each column: (n, k)"""
    n, k = S.n, S.k
    x = np.zeros((n, k))
    ok = np.zeros(k, bool)
    if S.ec.shape[0] == 0:
        # no rows in C: the stage positions
        ok[:] = True
        S.path = ["stage"] * k
    elif S.ee.shape[0] == 0:
        # the optimum of C alone (the first tile of each objective group fixed)
        S.path = ["ls"] * k
        keep = np.ones(n, bool)
        keep[_first_members(S.grp)] = False
        x[keep] = _normal_solve(S.C[:, keep], S.D)
        x, ok = _place_groups(S, x, range(k))
        for j in range(k):
            ok[j] = ok[j] and bool(np.all(S.A @ x[:, j] <= S.B[:, j] + S.tol[j]))
    if not ok.all():
        # the whole problem, refined on its active set (the first tile of each lineality group
        # fixed), then the groups placed again
        keep = np.ones(n, bool)
        keep[_first_members(S.lin)] = False
        Ck, Ak, Ek = S.C[:, keep], S.A[:, keep], S.Aeq[:, keep]
        for j in np.nonzero(~ok)[0]:
            S.path[j], S.bounded[j] = "fallback", False
            xj = np.zeros((n, 1))
            xj[keep, 0], it = _optimum(Ck, S.D[:, j], Ak, S.B[:, j], Ek, S.BEQ[:, j])
            S.iterations[j] += it
            x[:, j] = _place_groups(S, xj, [j])[0][:, 0]
    # mean zero in each lineality group (sums in index order, as accumarray's)
    cnt = np.bincount(S.lin)
    for j in range(k):
        x[:, j] -= (np.bincount(S.lin, weights=x[:, j]) / cnt)[S.lin]
    return x


def _normal_solve(C, d):
    """(C' C) \\ (C' d) for C' C positive definite (a sparse LU and a step of refinement); d may
    have columns (one factorization, each column solved alone)"""
    H = (C.T @ C).tocsc()
    lu = _splu(H)
    if d.ndim == 1:
        return _refined(lu, H, C.T @ d)
    return np.column_stack([_refined(lu, H, C.T @ d[:, j]) for j in range(d.shape[1])])


def _refined(lu, H, g):
    v = lu.solve(g)
    return v + lu.solve(g - H @ v)


def _optimum(C, d, G, h, E, e):
    """the exact optimum of min ||C u - d||^2, G u <= h, E u = e (no lineality left): an interior
    point refined on its active set, or the equalities' KKT system alone. (u, iterations)"""
    if G.shape[0] == 0:
        u = _eq_ls(C, d, E, e)
        if u is None:
            raise LsqlinError("no feasible point: the equalities are inconsistent")
        return u, 0
    u, _, z, y, it, Hf = _ipm(C, d, G, h, E, e)
    s = h - G @ u
    act = z > np.maximum(s, 1e-9 * (1.0 + _amax(z)))
    return _polish(C, d, G, h, E, e, u, act, z, y, Hf=Hf), it


def _place_groups(S, x, cols):
    """stitch_assignment_lsqlin's place_groups for the columns ``cols`` of the system (x: one
    column each): the offsets of the objective groups (the group of each lineality group's first
    tile held) with the least sum of squares of the rows of A between groups, within those rows'
    bounds. (x, ok); ok is False for a column if no offsets hold its bounds (x left as it was)."""
    ok = np.ones(len(cols), bool)
    P = S.placement()
    if P is None:
        return x, ok
    rows, G, lu, H, mov, kg = P
    Ar = S.A[rows]
    x = x.copy()
    for i, j in enumerate(cols):
        S.bounded[j] = False
        r0 = Ar @ x[:, i]
        s0 = S.B[rows, j] - r0
        c = -_refined(lu, H, G.T @ r0)
        if np.any(G @ c > s0 + S.tol[j]):
            # a bound holds them: the bounded least squares, refined on its active set
            try:
                c, it = _optimum(G, -r0, G, s0, _empty(G, (0, G.shape[1])), np.zeros(0))
            except LsqlinError:
                ok[i] = False
                continue
            S.iterations[j] += it
            S.bounded[j] = True
        cm = np.zeros(kg)
        cm[mov] = c
        x[:, i] = x[:, i] + cm[S.grp]
    return x, ok


# ------------------------------------------------------------------------------------------------
# the group method's step 3
# ------------------------------------------------------------------------------------------------


def free_group_offsets(placed, gid, d_shift, d_shift_pre, overlap) -> np.ndarray:
    """stitch_global_group_assignment's place_free_groups: the offsets (ng, 3) of the groups
    without nodes (``placed`` False), which keep them at their stage positions relative to the
    tiles of the other groups they overlap: per axis, the least squares of the shift differences
    ``d(q) - d(p)`` of the overlapping pairs (p, q) of tiles of two groups, at least one of them
    free (tiles of free groups at ``d_shift_pre`` plus their group's offset, the others at
    ``d_shift``), without bounds. Of each set of free groups linked by pairs and without a pair to
    a placed group, the first keeps offset 0. ``gid``: the 0-based group of each tile;
    ``overlap``: the tiles' overlap matrix."""
    placed = np.asarray(placed, bool).reshape(-1)
    gid = np.asarray(gid, np.int64).reshape(-1)
    d_shift = np.asarray(d_shift, np.float64)
    d_shift_pre = np.asarray(d_shift_pre, np.float64)
    ng = placed.size
    offset = np.zeros((ng, 3))
    if placed.all():
        return offset
    qq, pp = np.nonzero(np.asarray(overlap, bool).T)  # find(overlap_matrix): column-major
    use = (gid[pp] != gid[qq]) & ~(placed[gid[pp]] & placed[gid[qq]])
    p, q = pp[use], qq[use]
    free = np.nonzero(~placed)[0]
    k = free.size
    col = -np.ones(ng, np.int64)
    col[free] = np.arange(k)
    cp, cq = col[gid[p]], col[gid[q]]
    # the shift differences d(q) - d(p) = r0 + G * (offsets of the free groups)
    known = d_shift_pre.copy()
    pl = placed[gid]
    known[pl] = d_shift[pl]
    r0 = known[q] - known[p]
    rq, rp = np.nonzero(cq >= 0)[0], np.nonzero(cp >= 0)[0]
    G = _csr_of(
        np.r_[np.ones(rq.size), -np.ones(rp.size)],
        np.r_[rq, rp],
        np.r_[cq[rq], cp[rp]],
        (p.size, k),
    )
    # sets of free groups linked by pairs; those with a pair to a placed group are held by it, the
    # others keep their first group at offset 0
    ff = (cp >= 0) & (cq >= 0)
    comp = _labels(k, np.column_stack([cp[ff], cq[ff]]))
    held = np.zeros(int(comp.max()) + 1, bool)
    fp = (cp >= 0) ^ (cq >= 0)
    held[comp[np.where(cp[fp] >= 0, cp[fp], cq[fp])]] = True
    keep = np.ones(k, bool)
    keep[_first_members(comp)[~held]] = False
    c = np.zeros((k, 3))
    if keep.any():
        c[keep] = -_normal_solve(G[:, np.nonzero(keep)[0]], r0)
    offset[free] = c
    return offset


# ------------------------------------------------------------------------------------------------
# lsqlin: the problem
# ------------------------------------------------------------------------------------------------


class _Problem:
    def __init__(self, C, d, A, b, Aeq, beq):

        C = _csr(C, None, "C")
        if C.shape[0] == 0 or C.shape[1] == 0 or np.size(d) == 0:
            raise LsqlinError(
                "The first two arguments to LSQLIN cannot be empty matrices.",
                "optimlib:lsqlin:FirstTwoArgsEmpty",
            )
        n = C.shape[1]
        d = _vec(d, C.shape[0], "d", "optimlib:lsqlin:InvalidCAndD")
        A = _csr(A, n, "A")
        b = _vec(b, A.shape[0], "b", "optimlib:lsqlin:InvalidAAndB")
        Aeq = _csr(Aeq, n, "Aeq")
        beq = _vec(beq, Aeq.shape[0], "beq", "optimlib:lsqlin:InvalidAeqAndBeq")
        for name, v in (
            ("C", C.data),
            ("d", d),
            ("A", A.data),
            ("b", b),
            ("Aeq", Aeq.data),
            ("beq", beq),
        ):
            if not np.all(np.isfinite(v)):
                raise LsqlinError(f"{name} must be finite")
        self.C, self.d, self.A, self.b, self.Aeq, self.beq = C, d, A, b, Aeq, beq
        self.n, self.p, self.q = n, A.shape[0], Aeq.shape[0]
        cs = _difference_rows(C)
        as_ = _difference_rows(A)
        es = _difference_rows(Aeq)
        self.structured = cs is not None and as_ is not None and es is not None
        if self.structured:
            allr = np.concatenate([cs[0], as_[0], es[0]], axis=0)
            self.lineality = _labels(n, allr)
            self.ndirections = int(self.lineality.max()) + 1
        else:
            self._dense_structure()

    def _dense_structure(self):
        """lineality groups and bases for rows that are not differences (small problems)"""
        if self.n > 5000:
            raise LsqlinError(
                "rows that are not weighted differences are supported up to 5000 variables"
            )
        M = np.vstack([self.C.toarray(), self.A.toarray(), self.Aeq.toarray()])
        self.L = _null(M)  # lineality basis, orthonormal
        self.N = _null(np.vstack([self.C.toarray(), self.Aeq.toarray()]))
        # groups: variables that some lineality vector moves (connected through L's support)
        from scipy.sparse.csgraph import connected_components

        vi, ci = np.nonzero(np.abs(self.L) > 1e-12)
        nn = self.n + self.L.shape[1]
        G = _csr_of(np.ones(vi.size), vi, self.n + ci, (nn, nn))
        _, lab = connected_components(G, directed=False)
        lab = lab[: self.n]
        # the variables no lineality direction moves form one group
        moved = np.zeros(self.n, bool)
        moved[vi] = True
        if not moved.all():
            lab[~moved] = lab[~moved][0]
        _, first = np.unique(lab, return_index=True)
        rank = np.empty(lab.max() + 1, np.int64)
        rank[lab[np.sort(first)]] = np.arange(first.size)
        self.lineality = rank[lab]
        self.ndirections = self.L.shape[1]


def _solve_generic(P):
    """rows that are not differences: the exact optimum without the lineality directions (the
    solution orthogonal to them). Directions that only inequalities hold are left where the
    interior point ends; the variables they move are returned as free. (x, free, iterations)"""
    T, expand = _reduction(P)
    u, it = _optimum(P.C @ T, P.d, P.A @ T, P.b, P.Aeq @ T, P.beq)
    x = expand(u)
    N, L = P.N, P.L
    free = np.zeros(P.n, bool)
    if N.shape[1] > L.shape[1]:
        Q = N @ _null(L.T @ N) if L.shape[1] else N
        free = np.abs(Q).max(axis=1) > 1e-12
    return x, free, it


def _csr(M, n, name):
    import scipy.sparse as sp

    if M is None:
        return sp.csr_array((0, 0 if n is None else n))
    if not sp.issparse(M) and np.size(M) == 0:
        # an empty matrix keeps its columns; MATLAB's [] (0 x 0) takes n
        shape = np.shape(M)
        cols = shape[1] if len(shape) == 2 and shape[1] else (0 if n is None else n)
        rows = shape[0] if len(shape) == 2 else 0
        return sp.csr_array((rows, cols))
    if sp.issparse(M):
        M = sp.csr_array(M, dtype=np.float64)
    else:
        M = np.asarray(M, dtype=np.float64)
        if M.ndim == 1:
            M = M[None, :]
        if M.ndim != 2:
            raise LsqlinError(f"{name} must be a matrix")
        M = sp.csr_array(M)
    if n is not None and M.shape[1] != n:
        ident = {
            "A": "optimlib:lsqlin:CAndA",
            "Aeq": "optimlib:lsqlin:CAndAeq",
        }.get(name, "")
        raise LsqlinError(f"{name} must have {n} columns", ident)
    M.sum_duplicates()
    M.eliminate_zeros()
    return M


def _csr_of(vals, rows, cols, shape):
    """a CSR array of the entries (rows, cols, vals), with 32-bit indices where they fit (SciPy's
    arrays keep the indices' type; its matrix classes, deprecated in 2.0, took the smallest)"""
    import scipy.sparse as sp

    t = np.int32 if max(*shape, len(vals)) < 2**31 else np.int64
    return sp.csr_array((vals, (rows.astype(t), cols.astype(t))), shape=shape)


def _ready(M):
    """a SciPy CSR matrix of float64 values with sorted columns, no duplicates and no zeros: what
    ``_csr`` makes of it (it shares the arrays); else None"""
    import scipy.sparse as sp

    if not (sp.issparse(M) and M.format == "csr" and M.dtype == np.float64 and M.ndim == 2):
        return None
    # the arrays checked (with NumPy: no private SciPy routine outside the checked releases), not
    # SciPy's cached flag, which a caller's edit of them can leave stale: indptr not decreasing,
    # the columns of each row strictly increasing
    ip, ix = M.indptr, M.indices
    m = M.shape[0]
    if ip.shape != (m + 1,) or ip[0] != 0 or (m and not (ip[1:] >= ip[:-1]).all()):
        return None
    nnz = int(ip[-1])
    if ix.shape[0] < nnz or M.data.shape[0] < nnz:
        return None
    cols = ix[:nnz]
    first = np.zeros(nnz, bool)  # where a row's entries begin
    first[ip[:-1][ip[:-1] < nnz]] = True
    if nnz > 1 and not ((cols[1:] > cols[:-1]) | first[1:]).all():
        return None
    return M if M.data[:nnz].all() else None


def _vec(v, m, name, ident):
    if v is None:
        v = np.zeros(0)
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    if v.size != m:
        raise LsqlinError(f"{name} must have {m} elements", ident)
    return v


def _difference_rows(M):
    """(ends (m, 2) with -1 for zero rows, values v) if every row is zero or v (e_j - e_i), else
    None"""
    m = M.shape[0]
    nnz = np.diff(M.indptr)
    if np.any((nnz != 0) & (nnz != 2)):
        return None
    ends = -np.ones((m, 2), np.int64)
    val = np.zeros(m)
    r = np.nonzero(nnz == 2)[0]
    if r.size:
        st = M.indptr[r]
        c0, c1 = M.indices[st], M.indices[st + 1]
        v0, v1 = M.data[st], M.data[st + 1]
        if np.any(v0 != -v1):
            return None
        # v (e_j - e_i): j has +v
        pos = v1 > 0
        i = np.where(pos, c0, c1)
        j = np.where(pos, c1, c0)
        ends[r, 0], ends[r, 1] = i, j
        val[r] = np.abs(v1)
    return ends, val


def _labels(n, ends):
    """connected components of the rows' ends, numbered in order of their first variable"""
    e = ends[ends[:, 0] >= 0]
    if n <= SMALL:
        return _components(n, e)
    from scipy.sparse.csgraph import connected_components

    G = _csr_of(np.ones(len(e)), e[:, 0], e[:, 1], (n, n))
    _, lab = connected_components(G, directed=False)
    # renumber by first occurrence
    first = np.full(lab.max() + 1, n)
    np.minimum.at(first, lab, np.arange(n))
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    return rank[lab].astype(np.int64)


def _null(M, rtol=1e-10):
    if M.shape[0] == 0:
        return np.eye(M.shape[1])
    _, s, vt = np.linalg.svd(M, full_matrices=True)
    r = int(np.sum(s > rtol * max(1.0, s[0] if s.size else 0.0)))
    return vt[r:].T.copy()


# ------------------------------------------------------------------------------------------------
# small systems: SciPy's sparse kernels without its matrix objects
# ------------------------------------------------------------------------------------------------

# systems of up to this many variables (tiles) run on _Lean matrices: SciPy's objects cost a
# 12-tile solve most of its time in their construction and checks, not in their kernels. Larger
# systems keep SciPy's objects (_Lean gives them the same bits, a little faster).
SMALL = 400


_ST = []

# the fast path's self-check: [verdict] once made; the mode the check forces in its own thread
_GATE = []
_FORCE = threading.local()
_GATE_LOCK = threading.RLock()
renew_in_child(globals(), _GATE_LOCK=threading.RLock)  # (another thread may hold it at a fork)
# the self-check's records of intermediate results (a list while it runs, in its thread)
_REC = threading.local()
# SciPy releases (major, minor) whose private routines and orders of operations the fast path was
# checked against: the 1,996-result battery against the base and the gate's tests passed on each
# (1.13.0 to 1.18.1). To add a release: run both on it, then raise the bound. Any other release
# (an older or newer minor, or a development build of one) takes SciPy's objects. Development
# builds and release candidates of a checked minor (1.18.0rc1, 1.18.0.dev0) count as that minor:
# the self-check still runs on them and turns the fast path off where they differ.
SCIPY_CHECKED = ((1, 13), (1, 19))  # from, to (excluded)


def _lean_for(n):
    """whether a system of n variables runs on _Lean matrices: up to SMALL, if the self-check
    passed (the check itself forces either path)"""
    forced = getattr(_FORCE, "lean", None)
    if forced is not None:
        return forced
    return n <= SMALL and _fast_ok()


def _fast_ok():
    """the self-check's verdict, made on the first small system of the process: on a SciPy release
    in SCIPY_CHECKED, a few systems solved on _Lean matrices and on SciPy's objects (least squares,
    groups placed within bounds, equality rows with and without inequalities: the interior point,
    its matrix, the polish, both SuperLU modes), compared bit for bit in their results and their
    intermediates (the interior point's iterate before the polish; each factorization's
    permutations and a solve without refinement), and the interior-point matrix of a literal with
    rows of several entries compared with SciPy's in its arrays; the fast path only if nothing
    raised and everything is the same"""
    if not _GATE:
        with _GATE_LOCK:
            if not _GATE:
                ok, why = (
                    _self_check()
                    if _scipy_checked()
                    else (False, f"SciPy {_scipy_version()} is not a checked release")
                )
                if not ok:
                    _log().debug("lsq: small systems on SciPy's matrix objects: %s", why)
                _GATE.append(ok)
    return _GATE[0]


def _scipy_version():
    import scipy

    return getattr(scipy, "__version__", None)


def _scipy_checked():
    """whether this SciPy's release (major.minor) is in SCIPY_CHECKED (a version that is missing,
    not text or not of that form: no)"""
    import re

    v = _scipy_version()
    m = re.match(r"(\d+)\.(\d+)", v) if isinstance(v, str) else None
    if m is None:
        return False
    v = (int(m.group(1)), int(m.group(2)))
    return SCIPY_CHECKED[0] <= v < SCIPY_CHECKED[1]


def _fast_off(why):
    with _GATE_LOCK:
        _GATE[:] = [False]
    _log().debug("lsq: small systems on SciPy's matrix objects from now on: %s", why)


def _log():
    import logging

    return logging.getLogger(__name__)


def _gate_systems():
    """the self-check's systems: (C, d, A, b, Aeq, beq), literals of a few tiles"""
    # tiles 0-2 linked by C (least squares, SuperLU's symmetric mode on C'C, whose rows SciPy
    # leaves out of order); tile 3 free of C, its bounds to each of them hold it away from their
    # mean (the group placed within bounds: the interior point, its matrix with a row of 6
    # entries, the polish and its KKT system in SuperLU's other mode); tiles 4-6 a group of
    # their own, without rows
    C1 = np.zeros((3, 7))
    C1[[0, 1, 2], [0, 1, 2]], C1[[0, 1, 2], [1, 2, 0]] = -1.0, 1.0
    R1 = np.zeros((3, 7))
    R1[[0, 1, 2], [0, 1, 2]], R1[[0, 1, 2], 3] = -1.0, 1.0
    b1 = np.r_[9.0, 9.0, 9.0, -4.5, -4.5, -4.5]
    free = (C1, np.array([1.25, 0.5, -1.75]), np.vstack([R1, -R1]), b1, None, None)
    # equality rows linking two groups, with inequalities (the interior point's KKT systems with
    # them) and without (their own KKT system)
    C2 = np.zeros((4, 6))
    C2[[0, 1, 2, 3], [0, 1, 3, 4]], C2[[0, 1, 2, 3], [1, 2, 4, 5]] = -0.9, 0.9
    E2 = np.zeros((2, 6))
    E2[[0, 1], [1, 2]], E2[[0, 1], [4, 5]] = -1.0, 1.0
    R2 = np.zeros((3, 6))
    R2[[0, 1, 2], [0, 1, 2]], R2[[0, 1, 2], [3, 4, 5]] = -1.0, 1.0
    d2, b2, e2 = (
        np.array([2.3, -1.1, 0.7, 1.9]),
        np.r_[2.6, 2.6, 2.6, -1.2, -1.2, -1.2],
        np.array([1.7, 2.2]),
    )
    return [free, (C2, d2, np.vstack([R2, -R2]), b2, E2, e2), (C2, d2, None, None, E2, e2)]


def _self_check():
    """(ok, why): the gate's battery on both paths, compared bit for bit"""
    if _kernels() is None:
        return False, "SciPy has no sparse kernels module"
    try:
        out, rec = {}, {}
        for lean in (True, False):
            _FORCE.lean = lean
            _REC.out = rec[lean] = []
            out[lean] = [(assignment(*sy, info=(inf := {})), inf) for sy in _gate_systems()]
        lean_m, objects_m = _gate_matrices()
    except Exception as e:  # a private SciPy routine that changed
        return False, f"the check raised {type(e).__name__}: {e}"
    finally:
        _FORCE.lean = None
        _REC.out = None
    if len(rec[True]) != len(rec[False]):
        return False, "the check's paths differ in their steps"
    for got, want, what in [
        (out[True], out[False], "results"),
        (rec[True], rec[False], "intermediate results"),
        (lean_m, objects_m, "interior-point matrices"),
    ]:
        if not _same_bits(got, want):
            return False, f"the check's {what} differ"
    return True, ""


def _same_bits(a, b):
    """the same values bit for bit (arrays, lists and tuples of them, dicts, scalars)"""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(map(_same_bits, a, b))
    if isinstance(a, dict):
        return type(b) is dict and a.keys() == b.keys() and all(_same_bits(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def _record(kind, *values):
    """an intermediate result for the self-check (nothing outside it)"""
    out = getattr(_REC, "out", None)
    if out is not None:
        out.append((kind, *(np.array(v, copy=True) for v in values)))


def _record_lu(lu):
    if getattr(_REC, "out", None) is not None:
        n = lu.shape[0]
        _record("lu", lu.perm_c, lu.perm_r, lu.solve(np.linspace(1.0, 2.0, n)))
    return lu


def _gate_matrices():
    """the interior-point matrix (H + Gt diags(D) G + reg I) of a literal whose Gt has rows of
    3 to 6 entries and whose D is not constant: _IpmMatrix's arrays (entry order included) and
    SciPy's"""
    import scipy.sparse as sp

    m, r = 12, 6
    G = np.zeros((m, r))
    for i in range(m):
        G[i, i % r], G[i, (i * 5 + 1) % r], G[i, (i * 7 + 3) % r] = -1.0, 0.75 + 0.01 * i, 0.25
    C = np.zeros((5, r))
    for i in range(5):
        C[i, i], C[i, i + 1] = -0.9 - 0.02 * i, 0.9 + 0.03 * i
    D = 0.3 + np.arange(m) * 0.173
    reg = 1e-12 * 3.7
    Gs, Cs = sp.csr_array(G), sp.csr_array(C)
    H, Gt = (Cs.T @ Cs).tocsr(), Gs.T.tocsr()
    want = (H + Gt @ sp.diags_array(D) @ Gs + reg * sp.eye_array(r, format="csr")).tocsr()
    LG, LC = _as_lean(Gs), _as_lean(Cs)
    got = _IpmMatrix((LC.T @ LC).tocsr(), LG.T.tocsr(), LG)(D, reg)
    if got is None:
        return None, 0
    arrays = [
        (M.indptr[: r + 1], M.indices[: int(M.indptr[r])], M.data[: int(M.indptr[r])])
        for M in (got, want)
    ]
    return [np.asarray(a, np.int64) if i < 2 else a for i, a in enumerate(arrays[0])], [
        np.asarray(a, np.int64) if i < 2 else a for i, a in enumerate(arrays[1])
    ]


def _sparsetools_module():
    """SciPy's private module of compiled sparse kernels, or None"""
    try:
        from scipy.sparse import _sparsetools
    except ImportError:  # pragma: no cover - a SciPy without it: its matrix objects instead
        return None
    return _sparsetools


def _kernels():
    """SciPy's compiled sparse kernels (the ones its CSR and CSC objects call), or None"""
    if not _ST:
        need = (
            "csr_matvec",
            "csc_matvec",
            "csr_matmat_maxnnz",
            "csr_matmat",
            "csr_tocsc",
            "csr_plus_csr",
            "csr_row_index",
            "csr_has_canonical_format",
            "csr_sort_indices",
            "csr_hstack",
        )
        st = _sparsetools_module()
        _ST.append(st if st is not None and all(hasattr(st, f) for f in need) else None)
    return _ST[0]


class _Lean:
    """A CSR or CSC matrix (``fmt``) that runs SciPy's own sparse kernels on its arrays as SciPy's
    csr_array and csc_array run them (the same kernels, operands, formats and order of entries,
    and the same in-place sorts), without their objects' construction and checks: every value is
    the same bits as with SciPy's objects. Only the operations this module uses: ``@`` (a vector
    or a matrix), ``.T``, ``tocsr``/``tocsc``, ``+`` of CSR matrices, a scalar times it, ``abs``
    and ``max``, rows ``M[rows]`` and columns ``M[:, cols]``."""

    __slots__ = ("fmt", "indptr", "indices", "data", "shape", "_mv")

    def __init__(self, fmt, indptr, indices, data, shape):
        self.fmt = fmt
        self.indptr = indptr
        self.indices = indices
        self.data = data
        self.shape = shape
        self._mv = None  # (the matrix-vector kernel, its arguments before the vector)

    @classmethod
    def empty(cls, fmt, shape):
        major = shape[0] if fmt == "csr" else shape[1]
        z = np.zeros(0, np.int32)
        return cls(fmt, np.zeros(major + 1, np.int32), z, np.zeros(0), shape)

    def _major(self):
        return self.shape[0] if self.fmt == "csr" else self.shape[1]

    @property
    def nnz(self) -> int:
        return int(self.indptr[-1])

    @property
    def T(self):
        return _Lean(
            "csc" if self.fmt == "csr" else "csr",
            self.indptr,
            self.indices,
            self.data,
            self.shape[::-1],
        )

    def tocsr(self):
        return self if self.fmt == "csr" else self._converted()

    def tocsc(self):
        return self if self.fmt == "csc" else self._converted()

    def _converted(self):
        """csr_array.tocsc / csc_array.tocsr: csr_tocsc, sorted entries"""
        st = _kernels()
        major, minor = self._major(), self.shape[1] if self.fmt == "csr" else self.shape[0]
        nnz = self.nnz
        ip = np.empty(minor + 1, self.indptr.dtype)
        ix = np.empty(nnz, self.indptr.dtype)
        dx = np.empty(nnz)
        st.csr_tocsc(major, minor, self.indptr, self.indices, self.data, ip, ix, dx)
        return _Lean("csc" if self.fmt == "csr" else "csr", ip, ix, dx, self.shape)

    def canonical(self):
        """sum_duplicates in place, as SciPy's abs, max and splu do first (this module's matrices
        have no duplicates: sorting is all it does)"""
        st = _kernels()
        major = self._major()
        if not st.csr_has_canonical_format(major, self.indptr, self.indices):
            st.csr_sort_indices(major, self.indptr, self.indices, self.data)
            if not st.csr_has_canonical_format(major, self.indptr, self.indices):
                raise ValueError("duplicate entries")  # pragma: no cover - never built here
        return self

    def __abs__(self):
        self.canonical()
        nnz = self.nnz
        return _Lean(
            self.fmt,
            self.indptr.copy(),
            self.indices[:nnz].copy(),
            np.abs(self.data[:nnz]),
            self.shape,
        )

    def max(self):
        """the largest value, 0 included where an entry is not stored"""
        self.canonical()
        nnz = self.nnz
        if nnz == 0:
            return np.float64(0.0)
        m = np.maximum.reduce(self.data[:nnz])
        return np.maximum(np.float64(0.0), m) if nnz != self.shape[0] * self.shape[1] else m

    def __rmul__(self, a):
        """a scalar times the matrix (_mul_scalar)"""
        nnz = self.nnz
        return _Lean(
            self.fmt, self.indptr.copy(), self.indices[:nnz].copy(), self.data[:nnz] * a, self.shape
        )

    def __matmul__(self, other):
        if other.__class__ is _Lean:
            return self._matmul(other, _kernels())
        if self._mv is None:
            st = _kernels()
            fn = st.csr_matvec if self.fmt == "csr" else st.csc_matvec
            self._mv = (fn, (*self.shape, self.indptr, self.indices, self.data))
        if other.ndim != 1 or other.shape[0] != self.shape[1]:
            raise ValueError("_Lean multiplies vectors of its columns only")
        y = np.zeros(self.shape[0])
        fn, args = self._mv
        fn(*args, other, y)
        return y

    def _matmul(self, B, st):
        """_matmul_sparse: the other matrix in this one's format; CSC as the transposed CSR"""
        m, n = self.shape[0], B.shape[1]
        if self.fmt == "csr":
            s, o, M, N = self, B.tocsr(), m, n
        else:
            s, o, M, N = B.tocsc(), self, n, m
        nnz = st.csr_matmat_maxnnz(M, N, s.indptr, s.indices, o.indptr, o.indices)
        if nnz == 0:
            return _Lean.empty(self.fmt, (m, n))
        dt = self.indptr.dtype
        ip = np.empty(M + 1, dt)
        ix = np.empty(nnz, dt)
        dx = np.empty(nnz)
        st.csr_matmat(M, N, s.indptr, s.indices, s.data, o.indptr, o.indices, o.data, ip, ix, dx)
        k = int(ip[-1])
        return _Lean(self.fmt, ip, ix[:k], dx[:k], (m, n))

    def __add__(self, other):
        """_binopt(other, '_plus_') of CSR matrices: csr_plus_csr, then prune"""
        st = _kernels()
        if self.fmt != "csr":
            raise ValueError("_Lean adds CSR matrices only")
        o = other.tocsr()
        maxnnz = self.nnz + o.nnz
        dt = self.indptr.dtype
        ip = np.empty(self.indptr.shape, dt)
        ix = np.empty(maxnnz, dt)
        dx = np.empty(maxnnz)
        m, n = self.shape
        st.csr_plus_csr(
            m, n, self.indptr, self.indices, self.data, o.indptr, o.indices, o.data, ip, ix, dx
        )
        k = int(ip[-1])
        return _Lean("csr", ip, ix[:k], dx[:k], self.shape)

    def __getitem__(self, key):
        """rows ``M[rows]`` (indices or a mask; _major_index_fancy) and columns ``M[:, cols]``
        (_minor_index_fancy: the order of entries kept) of a CSR matrix"""
        if self.fmt != "csr":
            raise ValueError("_Lean indexes CSR matrices only")
        if isinstance(key, tuple):
            rows, cols = key
            if not (isinstance(rows, slice) and rows == slice(None)):
                raise ValueError("_Lean takes all rows or all columns")
            nnz = self.nnz
            dt = self.indptr.dtype
            cols = np.asarray(cols)
            if cols.dtype == bool:
                new = np.add.accumulate(cols, dtype=np.int64) - 1  # the new column of each kept one
                sel = cols[self.indices[:nnz]]
                to = new[self.indices[:nnz][sel]]
                ncol = int(new[-1]) + 1 if new.size else 0
            else:
                new = np.full(self.shape[1], -1, np.int64)
                new[cols] = np.arange(cols.size)
                to = new[self.indices[:nnz]]
                sel = to >= 0
                to = to[sel]
                ncol = int(cols.size)
            kept = np.zeros(nnz + 1, dt)
            np.add.accumulate(sel, dtype=dt, out=kept[1:])
            return _Lean(
                "csr", kept[self.indptr], to.astype(dt), self.data[:nnz][sel], (self.shape[0], ncol)
            )
        rows = np.asarray(key)
        if rows.dtype == bool:
            rows = np.nonzero(rows)[0]
        dt = self.indptr.dtype
        rows = rows.astype(dt)
        if rows.size == 0:
            return _Lean.empty("csr", (0, self.shape[1]))
        ip = np.zeros(rows.size + 1, dt)
        np.add.accumulate(self.indptr[rows + 1] - self.indptr[rows], out=ip[1:])
        k = int(ip[-1])
        ix = np.empty(k, dt)
        dx = np.empty(k)
        _kernels().csr_row_index(rows.size, rows, self.indptr, self.indices, self.data, ix, dx)
        return _Lean("csr", ip, ix, dx, (rows.size, self.shape[1]))


def _as_lean(M):
    """a SciPy CSR matrix as a _Lean one (its entries; 32-bit indices, as SciPy's for small
    matrices)"""
    ip = np.asarray(M.indptr, np.int32)
    nnz = int(ip[-1])
    return _Lean(
        M.format,
        ip,
        np.asarray(M.indices[:nnz], np.int32),
        np.asarray(M.data[:nnz], np.float64),
        M.shape,
    )


def _empty(like, shape):
    """``sp.csr_array(shape)`` of ``like``'s kind"""
    import scipy.sparse as sp

    return _Lean.empty("csr", shape) if isinstance(like, _Lean) else sp.csr_array(shape)


def _identity(n, like, fmt=None):
    """``sp.eye_array(n, format=fmt)`` (DIA without ``fmt``); for _Lean the CSR identity, which
    gives the same entries where SciPy converts the DIA one"""
    import scipy.sparse as sp

    if isinstance(like, _Lean):
        ip = np.arange(n + 1, dtype=np.int32)
        return _Lean("csr", ip, ip[:-1].copy(), np.ones(n), (n, n))
    return sp.eye_array(n, format=fmt)


def _diags(D, like):
    """``sp.diags_array(D)``; for _Lean the CSR matrix SciPy converts it to (zeros left out)"""
    import scipy.sparse as sp

    if not isinstance(like, _Lean):
        return sp.diags_array(D)
    nz = D != 0
    ip = np.zeros(D.size + 1, np.int32)
    np.add.accumulate(nz, dtype=np.int32, out=ip[1:])
    return _Lean("csr", ip, np.nonzero(nz)[0].astype(np.int32), D[nz], (D.size, D.size))


def _group_matrix(n, grp, kg, like):
    """``sp.csr_array((ones, (arange(n), grp)), shape=(n, kg))``: each variable's group"""
    if isinstance(like, _Lean):
        return _Lean(
            "csr", np.arange(n + 1, dtype=np.int32), grp.astype(np.int32), np.ones(n), (n, kg)
        )
    return _csr_of(np.ones(n), np.arange(n), grp, (n, kg))


def _vstack(top, bottom):
    """``sp.vstack([top, bottom]).tocsr()`` of CSR matrices (the arrays put one after the other)"""
    import scipy.sparse as sp

    if not isinstance(top, _Lean):
        return sp.vstack([top, bottom]).tocsr()
    if bottom.shape[0] == 0:
        return top  # (its entries as they are: a new matrix of them is the same)
    a, b = top.nnz, bottom.nnz
    ip = np.concatenate([top.indptr, bottom.indptr[1:] + a]).astype(np.int32)
    ix = np.concatenate([top.indices[:a], bottom.indices[:b]])
    dx = np.concatenate([top.data[:a], bottom.data[:b]])
    return _Lean("csr", ip, ix, dx, (top.shape[0] + bottom.shape[0], top.shape[1]))


def _bmat(blocks):
    """``sp.block_array(blocks, format="csc")`` of a 2 x 2 list; for _Lean blocks the canonical CSC
    matrix of their entries, as SciPy's (its entries are copied, sorted, none summed or dropped):
    the rows of each block row side by side (csr_hstack), the block rows one after the other,
    then csr_tocsc, which sorts each column's rows"""
    import scipy.sparse as sp

    if not isinstance(blocks[0][0], _Lean):
        return sp.block_array(blocks, format="csc")
    st = _kernels()
    rows = []
    for left, right in blocks:
        a, b = left.tocsr(), right.tocsr()
        m = a.shape[0]
        na, nb = a.nnz, b.nnz
        ip = np.empty(m + 1, np.int32)
        ix = np.empty(na + nb, np.int32)
        dx = np.empty(na + nb)
        if na + nb:
            st.csr_hstack(
                2,
                m,
                np.array([a.shape[1], b.shape[1]], np.int32),
                np.concatenate([a.indptr, b.indptr]).astype(np.int32),
                np.concatenate([a.indices[:na], b.indices[:nb]]).astype(np.int32),
                np.concatenate([a.data[:na], b.data[:nb]]),
                ip,
                ix,
                dx,
            )
        else:
            ip[:] = 0
        rows.append(_Lean("csr", ip, ix, dx, (m, a.shape[1] + b.shape[1])))
    return _vstack(rows[0], rows[1]).tocsc()


def _components(n, e):
    """connected components of the edges ``e`` (m, 2) of n vertices, numbered in order of their
    first vertex (a union-find for small graphs: each root is the lowest vertex of its tree)"""
    p = list(range(n))
    for a, b in e.tolist():
        while p[a] != a:
            p[a] = a = p[p[a]]
        while p[b] != b:
            p[b] = b = p[p[b]]
        if a < b:
            p[b] = a
        elif b < a:
            p[a] = b
    lab = [0] * n
    k = 0
    for i in range(n):
        r = p[i] = p[p[i]]  # the parent (lower) is resolved: p[i] is the root
        if r == i:
            lab[i] = k
            k += 1
        else:
            lab[i] = lab[r]
    return np.array(lab, np.int64)


# ------------------------------------------------------------------------------------------------
# solving
# ------------------------------------------------------------------------------------------------


def _unconstrained(P):
    """no inequalities and no equalities: MATLAB solves C \\ d (unique for full column rank)"""
    import scipy.sparse.linalg as sla

    H = (P.C.T @ P.C).tocsc()
    try:
        lu = sla.splu(H, permc_spec="MMD_AT_PLUS_A")
        x = lu.solve(P.C.T @ P.d)
    except RuntimeError:
        x = None
    if x is None or not np.all(np.isfinite(x)) or H.nnz == 0:
        raise LsqlinError("without constraints only full-rank C is supported (MATLAB: C \\ d)")
    return x


def _reduction(P):
    """x = T u without the lineality directions (rows that are not differences): u spans their
    orthogonal complement"""
    import scipy.sparse as sp

    L = P.L
    Q = _null(L.T) if L.shape[1] else np.eye(P.n)
    T = sp.csr_array(Q)
    return T, lambda u: Q @ u


def _splu(K, symmetric=True):
    """sparse LU (SuperLU: one thread, so the bits don't depend on the thread count); symmetric
    mode first for symmetric matrices, partial pivoting if that meets a zero pivot"""
    import scipy.sparse.linalg as sla

    K = K.tocsc()
    if isinstance(K, _Lean):
        K.canonical()  # as splu sorts SciPy's matrix in place (the caller's H is sorted too)
        return _record_lu(_lean_splu(K, symmetric))
    if symmetric:
        try:
            return _record_lu(
                sla.splu(
                    K,
                    permc_spec="MMD_AT_PLUS_A",
                    diag_pivot_thresh=0.0,
                    options={"SymmetricMode": True},
                )
            )
        except RuntimeError:
            pass
    return _record_lu(sla.splu(K))


# the options splu passes to SuperLU's gstrf: _splu's symmetric mode, and splu's defaults
_SLU_OPTIONS = (
    {
        "DiagPivotThresh": 0.0,
        "ColPerm": "MMD_AT_PLUS_A",
        "PanelSize": None,
        "Relax": None,
        "SymmetricMode": True,
    },
    {"DiagPivotThresh": None, "ColPerm": None, "PanelSize": None, "Relax": None},
)
_SLU = []


def _lean_splu(K, symmetric):
    """_splu of a canonical _Lean CSC matrix"""
    if K.shape[0] != K.shape[1]:  # (SuperLU takes n alone: as splu, refuse a matrix not square)
        raise ValueError("can only factor square matrices")
    nnz = K.nnz
    return _gstrf(K.shape[1], nnz, K.data[:nnz], K.indices[:nnz], K.indptr, symmetric)


def _gstrf(n, nnz, data, ind, ptr, symmetric):
    """_splu of the canonical CSC arrays of an n x n matrix: SuperLU's gstrf with what splu passes
    it, without its checks (or splu itself on a csc_array of the arrays, where SciPy has no such
    module)"""
    import scipy.sparse as sp

    if not _SLU:
        try:
            from scipy.sparse.linalg._dsolve import _superlu
        except ImportError:  # pragma: no cover - a SciPy without it
            _superlu = None
        _SLU.append(_superlu)
    ind = ind.astype(np.intc, copy=False)
    ptr = ptr.astype(np.intc, copy=False)
    for o in _SLU_OPTIONS[0 if symmetric else 1 :]:
        try:
            if _SLU[0] is None:  # pragma: no cover
                import scipy.sparse.linalg as sla

                return sla.splu(sp.csc_array((data, ind, ptr), shape=(n, n)), options=dict(o))
            return _SLU[0].gstrf(
                n, nnz, data, ind, ptr, csc_construct_func=sp.csc_array, ilu=False, options=dict(o)
            )
        except RuntimeError:
            if o is _SLU_OPTIONS[1]:
                raise
    raise AssertionError("unreachable")  # pragma: no cover


def _eq_ls(C, d, E, e, refine=4):
    """min ||C v - d||^2 subject to E v = e, by regularized iterative refinement of the KKT
    system (quasi-definite, so dependent rows are allowed). None if it does not converge."""
    r = C.shape[1]
    H = (C.T @ C).tocsr()
    g = C.T @ d
    q = E.shape[0]
    scale = max(1.0, abs(H).max() if H.nnz else 1.0)
    rho = 1e-10 * scale
    K = _bmat([[H + rho * _identity(r, H), E.T], [E, -rho * _identity(q, H)]])
    try:
        lu = _splu(K, symmetric=False)
    except RuntimeError:
        return None
    v = np.zeros(r)
    w = np.zeros(q)
    for _ in range(refine):
        r1 = g - H @ v - E.T @ w
        r2 = e - E @ v
        sol = lu.solve(np.concatenate([r1, r2]))
        v = v + sol[:r]
        w = w + sol[r:]
    if not np.all(np.isfinite(v)):
        return None
    # residual check: stationarity and equalities to rounding
    r1 = g - H @ v - E.T @ w
    r2 = e - E @ v
    tol = 1e-9 * (1.0 + np.abs(g).max(initial=0.0) + np.abs(e).max(initial=0.0))
    if np.abs(r1).max(initial=0.0) > tol or np.abs(r2).max(initial=0.0) > tol:
        return None
    return v


def _ipm(C, d, G, h, E, e):
    """Mehrotra's predictor-corrector for min 1/2 ||C u - d||^2, G u <= h, E u = e.
    Returns (u, s, z, y, iterations, (C' C, -C' d, max(1, max|C' C|))); raises LsqlinError if no
    feasible point is found."""
    r = C.shape[1]
    m = G.shape[0]
    q = E.shape[0]
    H = (C.T @ C).tocsr()
    f = -(C.T @ d)
    Gt = G.T.tocsr()
    Et = E.T.tocsr()
    scale = 1.0 + max(_amax(f), _amax(h), _amax(e))
    hmax = max(1.0, abs(H).max() if H.nnz else 1.0)
    rho = 1e-12 * hmax
    u = np.zeros(r)
    s = np.maximum(np.abs(h - G @ u), 1.0)
    z = np.ones(m)
    y = np.zeros(q)
    I_r = _identity(r, H, "csr")
    I_q = _identity(q, H, "csr")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        u, s, z, y, it = _ipm_loop(
            H, f, G, Gt, h, E, Et, e, u, s, z, y, I_r, I_q, rho, scale, m, q, r
        )
    rp = G @ u + s - h
    _record("ipm", u, s, z, y, it)
    if _amax(rp) > 1e-6 * scale or _amax(E @ u - e) > 1e-6 * scale:
        raise LsqlinError("no feasible point: the constraints are inconsistent")
    return u, s, z, y, it, (H, f, hmax)


def _ipm_loop(H, f, G, Gt, h, E, Et, e, u, s, z, y, I_r, I_q, rho, scale, m, q, r):
    best = None
    gram = _IpmMatrix(H, Gt, G) if isinstance(H, _Lean) else None
    for it in range(1, _MAXIT + 1):
        rd = H @ u + f + Gt @ z + (Et @ y if q else 0.0)  # (+ 0.0: Et @ y of no rows)
        rp = G @ u + s - h
        re = E @ u - e if q else e  # (e: no rows)
        sz = s * z
        mu = float(np.add.reduce(sz)) / m if m else 0.0
        err = max(_amax(rd), _amax(rp), _amax(re)) / scale
        if err < _TOL and mu < _TOL * scale:
            return u, s, z, y, it - 1
        if best is None or err + mu / scale < best[0]:
            best = (err + mu / scale, u, s, z, y, it - 1)  # (never changed in place)
        D = z / s
        lu = None
        for reg in (rho, 1e4 * rho, 1e8 * rho):
            if gram is not None and not q:
                try:
                    lu = gram.lu(D, reg)
                except RuntimeError:
                    continue
                if lu is not None:
                    break
            M = gram(D, reg) if gram is not None else None
            if M is None:
                M = (H + Gt @ _diags(D, H) @ G + reg * I_r).tocsr()
            try:
                if q:
                    lu = _splu(_bmat([[M, Et], [E, -reg * I_q]]), symmetric=False)
                else:
                    lu = _splu(M)
                break
            except RuntimeError:
                continue
        if lu is None:
            break

        res = (-rd, rp, D * rp, -rp, re, D, s, G, Gt, lu, q, r)
        du, ds, dz, dy = _ipm_step(sz, *res)
        a = _max_step(s, ds, z, dz)
        mu_aff = float(np.add.reduce((s + a * ds) * (z + a * dz))) / m
        sigma = (mu_aff / mu) ** 3 if mu > 0 else 0.0
        du, ds, dz, dy = _ipm_step(sz + ds * dz - sigma * mu, *res)
        tau = max(0.99, 1.0 - mu / scale)
        a = min(1.0, tau * _max_step(s, ds, z, dz))
        u = u + a * du
        s = s + a * ds
        z = z + a * dz
        if q:
            y = y + a * dy
        if not (np.isfinite(u).all() and (s > 0).all() and (z > 0).all()):
            break
    return best[1:]


def _amax(v):
    """``np.abs(v).max(initial=0.0)`` of a vector"""
    return np.maximum.reduce(np.abs(v)) if v.size else 0.0


class _IpmMatrix:
    """``(H + Gt @ diags(D) @ G + reg * I).tocsr()`` of _Lean matrices (diags: sp.diags_array) for
    the iterations of one interior-point solve, as SciPy computes it: ``Gt @ diags(D)`` has Gt's
    entries times D, each row's in reverse order (csr_matmat lists a row's columns last touched
    first), then SciPy's kernels (csr_matmat, csr_plus_csr twice). None where an entry of
    ``Gt @ diags(D)`` would be 0 (SciPy leaves it out: the caller's operations then)."""

    def __init__(self, H, Gt, G):
        ip = Gt.indptr
        nnz = Gt.nnz
        r = Gt.shape[0]
        row = np.repeat(np.arange(r), np.diff(ip))
        perm = ip[row] + ip[row + 1] - 1 - np.arange(nnz)
        self.st = _kernels()
        self.H, self.G, self.r, self.ip = H, G, r, ip
        self.ind = Gt.indices[perm]
        self.val = Gt.data[perm]
        self.maxnnz = (
            self.st.csr_matmat_maxnnz(r, G.shape[1], ip, self.ind, G.indptr, G.indices)
            if nnz
            else 0
        )
        self.eye = np.arange(r + 1, dtype=ip.dtype)
        self.one = np.ones(r)
        nx, nh, dt = self.maxnnz, H.nnz, ip.dtype
        # the kernels' outputs, reused: a matrix is factorized before the next one is made
        self.out = [
            (np.empty(r + 1, dt), np.empty(n, dt), np.empty(n))
            for n in (nx, nh + nx, nh + nx + r, nh + nx + r)
        ]

    def __call__(self, D, reg):
        if self.maxnnz == 0:
            return None
        t = self.val * D[self.ind]
        if not t.all():
            return None
        st, H, G, r = self.st, self.H, self.G, self.r
        (ip1, ix1, dx1), (ip2, ix2, dx2), (ip3, ix3, dx3) = self.out[:3]
        st.csr_matmat(r, r, self.ip, self.ind, t, G.indptr, G.indices, G.data, ip1, ix1, dx1)
        st.csr_plus_csr(r, r, H.indptr, H.indices, H.data, ip1, ix1, dx1, ip2, ix2, dx2)
        e = self.eye
        st.csr_plus_csr(r, r, ip2, ix2, dx2, e, e, self.one * reg, ip3, ix3, dx3)
        k = int(ip3[-1])
        return _Lean("csr", ip3, ix3[:k], dx3[:k], (r, r))

    def lu(self, D, reg):
        """``_splu(self(D, reg))`` (None as self's): its CSC form by csr_tocsc (sorted columns,
        so SciPy's splu changes nothing) factorized"""
        M = self(D, reg)
        if M is None:
            return None
        r = self.r
        ip, ix, dx = self.out[3]
        self.st.csr_tocsc(r, r, M.indptr, M.indices, M.data, ip, ix, dx)
        k = int(ip[-1])
        return _record_lu(_gstrf(r, k, dx[:k], ix[:k], ip, True))


def _ipm_step(rc, nrd, rp, Drp, nrp, re, D, s, G, Gt, lu, q, r):
    """the Newton step for the complementarity target rc (the factorization of the iteration;
    nrd, Drp and nrp: -rd, D * rp and -rp)"""
    rcs = rc / s
    rhs = nrd - Gt @ (Drp - rcs)
    if q:
        sol = lu.solve(np.concatenate([rhs, -re]))
        du, dy = sol[:r], sol[r:]
    else:
        du, dy = lu.solve(rhs), np.zeros(0)
    Gdu = G @ du
    dz = D * (Gdu + rp) - rcs
    ds = nrp - Gdu
    return du, ds, dz, dy


def _max_step(s, ds, z, dz):
    """the longest step along (ds, dz) that keeps s and z (> 0) positive: the least -v / dv where
    dv < 0, inf if none"""
    return min(_step(s, ds), _step(z, dz))


def _step(v, dv):
    neg = dv < 0
    t = -v[neg] / dv[neg]
    return float(np.minimum.reduce(t)) if t.size else np.inf


def _polish(C, d, G, h, E, e, u, active, z, y, refine=6, rounds=30, Hf=None):
    """the optimum on the interior-point solution's active set, by proximal iterative
    refinement of the KKT system of its rows (active inequalities as equalities, the
    equalities), then a primal active-set correction: rows with a negative multiplier leave,
    violated rows join. The interior-point solution if that does not end optimal. ``Hf``: C' C,
    -C' d and max(1, max|C' C|) if the caller has them."""
    r = C.shape[1]
    if Hf is None:
        H = (C.T @ C).tocsr()
        Hf = (H, -(C.T @ d), max(1.0, abs(H).max() if H.nnz else 1.0))
    H, f, scale = Hf
    rho = 1e-9 * scale
    tol = 1e-9 * (1.0 + _amax(h))
    act = active.copy()
    zw = z.copy()
    Hr = H + rho * _identity(r, H)  # (the same in every round)
    for _ in range(rounds):
        B = _vstack(G[act], E)
        c = np.concatenate([h[act], e])
        w = np.concatenate([np.maximum(zw[act], 0.0), y])
        k = B.shape[0]
        K = _bmat([[Hr, B.T], [B, -rho * _identity(k, H)]])
        try:
            lu = _splu(K, symmetric=False)
        except RuntimeError:
            return u
        v = u.copy()
        BT = B.T
        for _ in range(refine):
            sol = lu.solve(np.concatenate([-(H @ v + f + BT @ w), c - B @ v]))
            v = v + sol[:r]
            w = w + sol[r:]
        if not np.isfinite(v).all():
            return u
        na = np.count_nonzero(act)
        lam = w[:na]
        slack = h - G @ v
        neg = lam < -tol
        viol = (slack < -tol) & ~act
        if not neg.any() and not viol.any():
            return v
        idx = np.nonzero(act)[0]
        act[idx[neg]] = False
        zw[idx] = np.where(neg, 0.0, lam)
        if viol.any():
            # the most violated row joins (with a multiplier of 0 to start)
            j = int(np.argmin(np.where(viol, slack, np.inf)))
            act[j] = True
            zw[j] = 0.0
    return u
