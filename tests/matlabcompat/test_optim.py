"""MATLAB's lsqnonlin with bounds (matlabcompat.optim): oracle cases of random smooth fits (an
exponential decay with an offset fitted to noisy data, bounded, from starts inside the bounds),
with every output of the fits, and of starts outside the bounds or on them."""

import numpy as np

from petakit5d.core.dtypes import NAN
from petakit5d.matlabcompat import elementary as el
from petakit5d.matlabcompat import optim
from petakit5d.testing import oracle, synth
from petakit5d.testing.cases import Case, In, Value
from petakit5d.testing.compare import Custom, ignore, tol

T = np.arange(25, dtype=np.float64) / 5

DECAY_CODE = (
    "t = in{1}; Y = in{2}; X0 = in{3}; LB = in{4}; UB = in{5}; TOL = in{6}; n = size(Y, 1); "
    "X = zeros(n, 3); out4 = zeros(n, 1); out5 = out4; out6 = out4; out7 = out4; out8 = out4; "
    "for i = 1 : n, y = Y(i, :); "
    "opts = optimset('Display', 'off', 'TolFun', TOL(i), 'TolX', TOL(i), 'MaxFunEvals', 1e4, "
    "'MaxIter', 1e4, 'Jacobian', 'off'); "
    "[x, rn, ~, flag, o] = lsqnonlin(@(p) p(1) * exp(-p(2) * t) + p(3) - y, X0(i, :), LB(i, :), "
    "UB(i, :), opts); "
    "X(i, :) = x; out4(i) = rn; out5(i) = flag; out6(i) = o.iterations; "
    "out7(i) = o.funcCount; out8(i) = o.firstorderopt; end; "
    "out = {X(:, 1), X(:, 2), X(:, 3), out4, out5, out6, out7, out8};"
)


def decay_problems(n: int = 100):
    """y = p1 exp(-p2 t) + p3 plus noise (a sum of uniforms), bounds [0 0 -2] to [3 or 10, 1 or
    5, 2], a start inside them, TolFun = TolX = 1e-6 or 1e-8 (MATLAB's exp: el.exp)"""
    rng = synth.CounterRNG(2026, "lsqnonlin/decay")
    Y, X0, LB, UB, TOL = [], [], [], [], []
    for _ in range(n):
        u = rng.uniform(10)
        p = np.array([0.5 + 4.5 * u[0], 0.1 + 1.9 * u[1], -1 + 2 * u[2]])
        noise = (rng.uniform((4, T.size)).sum(axis=0) - 2.0) * 0.05
        y = p[0] * el.exp(-p[1] * T) + p[2] + noise
        lb = np.array([0.0, 0.0, -2.0])
        ub = np.array([3.0 if u[3] < 0.5 else 10.0, 1.0 if u[4] < 0.5 else 5.0, 2.0])
        x0 = lb + (ub - lb) * (0.05 + 0.9 * u[5:8])
        Y.append(y)
        X0.append(x0)
        LB.append(lb)
        UB.append(ub)
        TOL.append(1e-6 if u[8] < 0.5 else 1e-8)
    return [
        T[None, :],
        np.array(Y),
        np.array(X0),
        np.array(LB),
        np.array(UB),
        np.array(TOL)[:, None],
    ]


def _decay(t, Y, X0, LB, UB, TOL):
    t = np.asarray(t).ravel()
    n = Y.shape[0]
    out = [np.zeros((n, 1)) for _ in range(8)]
    for i in range(n):
        y = Y[i]
        r = optim.lsqnonlin(
            lambda p, y=y: p[0] * el.exp(-p[1] * t) + p[2] - y,
            X0[i], LB[i], UB[i],
            tol_fun=float(TOL[i, 0]), tol_x=float(TOL[i, 0]), max_fun_evals=10000, max_iter=10000,
        )  # fmt: skip
        for j in range(3):
            out[j][i] = r.x[j]
        out[3][i] = r.resnorm
        out[4][i] = r.exitflag
        out[5][i] = r.iterations
        out[6][i] = r.func_count
        out[7][i] = r.first_order_opt
    return out


# starts outside the bounds, or on them: the first point lsqnonlin evaluates its function at (the
# start it moved inside), recorded by a helper; then the review's fit from such starts
START_CODE = (
    "X0 = in{1}; LB = in{2}; UB = in{3}; n = size(X0, 1); out1 = zeros(n, size(X0, 2)); "
    "out2 = cell(n, 1); "
    "for i = 1 : n, out2{i} = ''; try, out1(i, :) = pkpy_lsq_start(X0(i, :), LB(i, :), UB(i, :)); "
    "catch err, out1(i, :) = NaN; out2{i} = err.identifier; end; end; out = {out1, out2};"
)


def start_problems():
    inf = np.inf
    rows = [
        # x0, lb, ub (two variables)
        ([-0.5, 1.0], [0.0, 0.0], [1.0, 3.0]),
        ([1.5, 1.0], [0.0, 0.0], [1.0, 3.0]),
        ([-0.5, 4.0], [0.0, 0.0], [1.0, 3.0]),
        ([0.0, 1.0], [0.0, 0.0], [1.0, 3.0]),
        ([1.0, 3.0], [0.0, 0.0], [1.0, 3.0]),
        ([-0.0, 0.0], [0.0, -1.0], [2.0, 0.0]),
        ([-3.0, 1.0], [-2.0, 0.0], [-1.0, 3.0]),
        ([-5.0, -7.0], [-1.0, 10.0], [-1.0 + 2.0**-20, 11.0]),
        ([-1e6, 1e6], [0.0, 0.0], [1e-3, 1e-3]),
        ([0.3, 0.7], [0.1, -0.2], [0.7, 0.3]),
        ([0.5, 0.5], [0.5, 0.5], [0.5, 0.75]),
        # one bound
        ([-5.0, 1.0], [0.0, -inf], [inf, inf]),
        ([0.0, 1.0], [0.0, -inf], [inf, inf]),
        ([100.0, -3.0], [1.0, 0.0], [inf, inf]),
        ([0.999, 1.0], [1.0, 0.0], [inf, 3.0]),
        ([-7.0, 1.0], [-2.5, -inf], [inf, inf]),
        ([-7.0, 1.0], [250.0, -inf], [inf, inf]),
        ([-7.0, 1.0], [1e-3, -inf], [inf, inf]),
        ([-7.0, 1.0], [-1e5, -inf], [inf, inf]),
        ([5.0, 1.0], [-inf, -inf], [2.0, inf]),
        ([2.0, 1.0], [-inf, -inf], [2.0, inf]),
        ([9.0, 1.0], [-inf, -inf], [-2.5, inf]),
        ([9.0, 1.0], [-inf, -inf], [250.0 - 300.0, inf]),
        ([1e9, 1.0], [-inf, -inf], [1e-3, inf]),
        ([1e9, 1.0], [-inf, -inf], [1e5, inf]),
        # inside: not moved
        ([0.7, -40.0], [0.0, -inf], [1.0, inf]),
    ]
    return [np.array([r[i] for r in rows]) for i in range(3)]


def _starts(X0, LB, UB):
    n = X0.shape[0]
    out1 = np.zeros(X0.shape)
    out2 = []
    for i in range(n):
        first = []

        def f(p, first=first):
            if not first:
                first.append(p.copy())
            return p - 0.25

        try:
            optim.lsqnonlin(f, X0[i], LB[i], UB[i], max_iter=0)
        except optim.LsqnonlinError as e:
            out1[i] = NAN
            out2.append(e.identifier)
            continue
        out1[i] = first[0]
        out2.append("")
    return out1, out2


FIT_CODE = (
    "X0 = in{1}; n = size(X0, 1); out1 = zeros(n, 2); out2 = zeros(n, 1); out3 = out2; "
    "out4 = out2; out5 = out2; "
    "opts = optimset('TolFun', 1e-8, 'TolX', 1e-8, 'Display', 'off'); "
    "f = @(p) [p(1) - 0.3, p(2) - 2.0, p(1) * p(2) - 0.5]; "
    "for i = 1 : n, [x, rn, ~, flag, o] = lsqnonlin(f, X0(i, :), [0 0], [1 3], opts); "
    "out1(i, :) = x; out2(i) = rn; out3(i) = flag; out4(i) = o.iterations; "
    "out5(i) = o.funcCount; end; out = {out1, out2, out3, out4, out5};"
)
FIT_X0 = np.array([[0.0, 1.0], [0.5, 3.0], [-0.5, 1.0], [0.5, 4.0], [0.5, 1.5], [2.0, -1.0],
                   [1.0, 3.0], [-0.25, 3.5]])  # fmt: skip


def _fits(X0):
    n = X0.shape[0]
    out = [np.zeros((n, 2))] + [np.zeros((n, 1)) for _ in range(4)]
    for i in range(n):
        r = optim.lsqnonlin(
            lambda p: np.array([p[0] - 0.3, p[1] - 2.0, p[0] * p[1] - 0.5]),
            X0[i], [0.0, 0.0], [1.0, 3.0], tol_fun=1e-8, tol_x=1e-8,
        )  # fmt: skip
        out[0][i] = r.x
        out[1][i] = r.resnorm
        out[2][i] = r.exitflag
        out[3][i] = r.iterations
        out[4][i] = r.func_count
    return out


# lower bounds above upper ones: what MATLAB returns (measured, task Y06's review)
CROSSED_CODE = (
    "X0 = in{1}; LB = in{2}; UB = in{3}; n = size(X0, 1); out1 = zeros(n, size(X0, 2)); "
    "out2 = zeros(n, 1); out3 = out2; out4 = out2; out5 = cell(n, 1); "
    "for i = 1 : n, out5{i} = ''; try, [x, ~, ~, flag, o] = lsqnonlin(@(p) p - 0.25, X0(i, :), "
    "LB(i, :), UB(i, :), optimset('Display', 'off')); out1(i, :) = x; out2(i) = flag; "
    "out3(i) = o.funcCount; out4(i) = o.iterations; "
    "catch err, out1(i, :) = NaN; out2(i) = NaN; out3(i) = NaN; out4(i) = NaN; "
    "out5{i} = err.identifier; end; end; out = {out1, out2, out3, out4, out5};"
)
_I, _N = np.inf, np.nan
# crossed bounds; then bounds MATLAB rejects first: NaN, a lower bound of +Inf, an upper of -Inf
CROSSED = [
    np.array([[0.5, 0.5], [2.0, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5],
              [0.5, 0.5], [0.5, 0.5]]),
    np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [_N, 0.0], [0.0, 0.0],
              [_I, _I], [-_I, -_I]]),
    np.array([[0.0, 1.0], [0.0, 1.0], [-1.0, 1.0], [0.0, -_I], [1.0, 1.0], [0.0, _N],
              [_I, _I], [-_I, -_I]]),
]  # fmt: skip


def _crossed(X0, LB, UB):
    n = X0.shape[0]
    out = [np.zeros(X0.shape)] + [np.zeros((n, 1)) for _ in range(3)] + [[]]
    for i in range(n):
        try:
            r = optim.lsqnonlin(lambda p: p - 0.25, X0[i], LB[i], UB[i])
        except optim.LsqnonlinError as e:
            out[0][i] = NAN
            out[1][i] = out[2][i] = out[3][i] = NAN
            out[4].append(e.identifier)
            continue
        out[0][i] = r.x
        out[1][i] = r.exitflag
        out[2][i] = r.func_count
        out[3][i] = r.iterations
        out[4].append("")
    return out


# the six problems of the kernel pin optim.lsqnonlin (tests/platform/_kernel_cases.py), with every
# output MATLAB gives: the mode fit and the scale fit of the lifetime analysis, an exponential
# decay with and without an active bound, Rosenbrock's function at a bound, a linear one
PIN_CODE = (
    "xm = in{1}; fm = in{2}; xb = in{3}; fb = in{4}; ref = in{5}; grid = in{6}; t = in{7}; "
    "y = in{8}; "
    "F = {@(p) pkpy_lsq_mode(p, xm, fm), @(p) pkpy_lsq_scale(p, xb, fb, ref, grid), "
    "@(p) p(1) * exp(-p(2) * t) - y, @(p) p(1) * exp(-p(2) * t) - y, "
    "@(p) [10 * (p(2) - p(1) * p(1)), 1 - p(1)], @(p) [p(1) - 10, 2 * p(2) + 1]}; "
    "X0 = {[0.5 10 1], [1 0], [1 0.1], [1 0.1], [-1.2 1], [0 0]}; "
    "LB = {[0 0 0], [0 -1], [0 0], [0 0], [-2 -2], [-Inf -5]}; "
    "UB = {[1 Inf Inf], [Inf 1], [Inf 10], [2.5 10], [0.5 2], [1 Inf]}; "
    "TL = [1e-8 1e-6 1e-8 1e-8 1e-10 1e-12]; out1 = cell(6, 1); out2 = zeros(6, 1); "
    "out3 = out2; out4 = out2; out5 = out2; "
    "for i = 1 : 6, opts = optimset('Display', 'off', 'TolFun', TL(i), 'TolX', TL(i)); "
    "[x, rn, ~, flag, o] = lsqnonlin(F{i}, X0{i}, LB{i}, UB{i}, opts); out1{i} = x; "
    "out2(i) = rn; out3(i) = flag; out4(i) = o.iterations; out5(i) = o.funcCount; end; "
    "out = {out1, out2, out3, out4, out5};"
)


def _pin_data():
    from petakit5d.matlabcompat.interp import interp1

    def normal(name, n, scale):
        return synth.CounterRNG(0, f"e04/{name}").normal(n) * scale

    xm = np.sort(normal("lqm", 300, 2.0) + 10.0)
    fm = np.arange(1.0, 301.0) / 300
    xa = np.unique(el.exp(3.0 + normal("lqa", 250, 1.0)))
    xb = np.unique(1.3 * el.exp(3.0 + normal("lqb", 200, 1.0)))
    fa, fb = np.arange(1.0, xa.size + 1) / xa.size, np.arange(1.0, xb.size + 1) / xb.size
    grid = np.linspace(xa[2], xa[-3], 1000)
    ref = np.concatenate(([0.0], interp1(xa, fa, grid[1:])))
    t = np.arange(20.0) / 4
    y = 3.0 * el.exp(-0.7 * t) + 0.05 * np.where(np.arange(20) % 3 == 0, 1.0, -0.5)
    return [v[None, :] for v in (xm, fm, xb, fb, ref, grid, t, y)]


def _pin_fits(xm, fm, xb, fb, ref, grid, t, y):
    from petakit5d.matlabcompat import special as sp
    from petakit5d.matlabcompat.interp import interp1

    xm, fm, xb, fb, ref, grid, t, y = (np.ravel(v) for v in (xm, fm, xb, fb, ref, grid, t, y))

    def mode(p):
        F = (p[0] * (0.5 * (1 + sp.erf((xm - p[1]) / np.sqrt(2.0) / p[2]))) - fm) / xm.size
        F[xm > p[1]] = 0
        return F

    def scale(p):
        v = interp1(xb, fb, grid[1:] / p[0])
        F = np.concatenate(([0.0], p[1] + (1 - p[1]) * v - ref[1:]))
        F[np.isnan(F)] = 0
        return F

    inf = np.inf
    problems = [
        (mode, [0.5, 10.0, 1.0], [0.0, 0.0, 0.0], [1.0, inf, inf], 1e-8),
        (scale, [1.0, 0.0], [0.0, -1.0], [inf, 1.0], 1e-6),
        (lambda p: p[0] * el.exp(-p[1] * t) - y, [1.0, 0.1], [0.0, 0.0], [inf, 10.0], 1e-8),
        (lambda p: p[0] * el.exp(-p[1] * t) - y, [1.0, 0.1], [0.0, 0.0], [2.5, 10.0], 1e-8),
        (lambda p: np.array([10.0 * (p[1] - p[0] * p[0]), 1.0 - p[0]]), [-1.2, 1.0],
         [-2.0, -2.0], [0.5, 2.0], 1e-10),
        (lambda p: np.array([p[0] - 10.0, 2.0 * p[1] + 1.0]), [0.0, 0.0], [-inf, -5.0],
         [1.0, inf], 1e-12),
    ]  # fmt: skip
    out = [[]] + [np.zeros((6, 1)) for _ in range(4)]
    for i, (fun, x0, lb, ub, tl) in enumerate(problems):
        r = optim.lsqnonlin(fun, x0, lb, ub, tol_fun=tl, tol_x=tl)
        out[0].append(r.x[None, :])
        out[1][i] = r.resnorm
        out[2][i] = r.exitflag
        out[3][i] = r.iterations
        out[4][i] = r.func_count
    return out


# parity/detection.md L1 (measured on lsqnonlin.decay_random, task Y06): the same numbers of
# iterations and evaluations as MATLAB in 90 of the 100 fits; x within 1e-6 relative in 82 and
# within 1e-4 in 96 (52 of the 55 without an active bound within 1e-6), at most 1.3e-3 where a
# bound is active at the solution; resnorm within 3.9e-7; the exit flag the same in 94
# (test_the_random_fits_hold_l1s_shares holds these shares)
L1 = "parity/detection.md L1: lsqnonlin's steps"
TOL_X = tol(reason=L1, rel=2e-3, abs=1e-12)
TOL_RESNORM = tol(reason=L1, rel=1e-6)
TOL_PATH = tol(reason=L1, rel=1e-6, abs=1e-12)
# the pin's problems: the mode fit (L3's non-smooth objective) 1.2e-5 relative, the others 6e-10;
# the exit flags MATLAB's in all 6; the linear problem takes 4 iterations to MATLAB's 6
TOL_PIN = tol(reason=f"{L1}; parity/detection.md L3: the mode fit", rel=2e-5, abs=1e-12)


def at_most(share: float, what: str) -> Custom:
    """at most this share of the values differ (exit flags, iteration counts)"""

    def fn(ref, act):
        r, a = np.asarray(ref.data).ravel(), np.asarray(act.data).ravel()
        if r.shape != a.shape:
            return [f"{what}: size {r.shape} against {a.shape}"]
        n = int(np.sum(r != a))
        return (
            [f"{what}: {n} of {r.size} differ (at most {share:.0%})"] if n > share * r.size else []
        )

    return Custom(fn, f"at most {share:.0%} of the {what} differ ({L1})")


CASES = [
    Case(
        "lsqnonlin.decay_random",
        code=DECAY_CODE,
        args=[In(k) for k in ("t", "Y", "X0", "LB", "UB", "TOL")],
        nargout=8,
        python=_decay,
        compare={
            0: TOL_X,
            1: TOL_X,
            2: TOL_X,
            3: TOL_RESNORM,
            4: at_most(0.1, "exit flags"),
            5: at_most(0.15, "iteration counts"),
            6: at_most(0.15, "evaluation counts"),
            7: ignore(
                f"{L1}: the first-order optimality of a solution at a bound follows x's last bits"
            ),
        },
        inputs={
            k: Value(lambda i=i: decay_problems()[i])
            for i, k in enumerate(("t", "Y", "X0", "LB", "UB", "TOL"))
        },
    ),
    Case(
        "lsqnonlin.start_moved",
        code=START_CODE,
        args=[In("X0"), In("LB"), In("UB")],
        nargout=2,
        python=_starts,
        helpers=["tests/matlabcompat/matlab_optim"],
        inputs={
            k: Value(lambda i=i: start_problems()[i]) for i, k in enumerate(("X0", "LB", "UB"))
        },
    ),
    Case(
        "lsqnonlin.start_outside_fits",
        code=FIT_CODE,
        args=[FIT_X0],
        nargout=5,
        python=_fits,
        compare={0: TOL_PATH, 1: TOL_PATH},
    ),
]


CASES += [
    Case(
        "lsqnonlin.bounds_crossed",
        code=CROSSED_CODE,
        args=[In("X0"), In("LB"), In("UB")],
        nargout=5,
        python=_crossed,
        inputs={k: Value(lambda i=i: CROSSED[i]) for i, k in enumerate(("X0", "LB", "UB"))},
    ),
    Case(
        "lsqnonlin.pin_problems",
        code=PIN_CODE,
        args=[In(k) for k in ("xm", "fm", "xb", "fb", "ref", "grid", "t", "y")],
        nargout=5,
        python=_pin_fits,
        helpers=["tests/matlabcompat/matlab_optim"],
        inputs={
            k: Value(lambda i=i: _pin_data()[i])
            for i, k in enumerate(("xm", "fm", "xb", "fb", "ref", "grid", "t", "y"))
        },
        compare={
            0: TOL_PIN,
            1: TOL_PIN,
            3: at_most(0.2, "iteration counts"),
            4: at_most(0.2, "evaluation counts"),
        },
    ),
]


@oracle.parametrize(CASES)
def test_matlab(case, tmp_path):
    oracle.check(case, tmp_path)


def test_the_random_fits_hold_l1s_shares():
    """parity row L1's claim on lsqnonlin.decay_random, fit by fit (the largest relative
    difference of x): at least 80 of the 100 within 1e-6, 95 within 1e-4, none beyond 2e-3; at
    least 90 exit flags equal (MATLAB's reference from the store or the manifest)"""
    case = CASES[0]
    ref = oracle.reference(case)
    m = [np.asarray(o.data, dtype=np.float64).ravel() for o in ref.outputs]
    p = [np.asarray(o, dtype=np.float64).ravel() for o in _decay(*decay_problems())]
    mx, px = np.column_stack(m[:3]), np.column_stack(p[:3])
    rel = np.max(np.abs(px - mx) / np.maximum(np.abs(mx), 1e-300), axis=1)
    assert rel.size == 100
    assert np.sum(rel <= 1e-6) >= 80, np.sort(rel)[-25:]
    assert np.sum(rel <= 1e-4) >= 95
    assert rel.max() <= 2e-3
    assert np.sum(m[4] == p[4]) >= 90
