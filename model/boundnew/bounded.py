"""Hindsight savings bound at given cavern and regular orders. Units t, h, kEUR."""

import os

for v in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
from pathlib import Path
import sys, time, ctypes, warnings
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.optimize import linprog, OptimizeWarning

warnings.filterwarnings(
    "ignore", category=OptimizeWarning, message="Unrecognized options detected:.*threads.*"
)
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "secure"))
from engine import h, seeds, profile, calc
from choices import choose, annual


def reduce(x, F, S, base):
    # Cut immediately after full reference stocks. Keep segments containing
    # emergency use in full, aggregate other stretches separately by calendar year.
    n = len(x)
    cuts = np.unique(np.r_[0, np.where(base[:, 2] == F)[0] + 1, n])
    active = np.repeat(np.maximum.reduceat(base[:, 8], cuts[:-1]) > 1e-10, np.diff(cuts))
    select = np.where(active | np.r_[True, active[:-1]] | (np.arange(n) % 8760 == 0))[0]
    duration = np.diff(np.r_[select, n])
    assert (duration[active[select]] == 1).all()
    return select, active[select], duration


def oracle(x, F, S, base, P):
    sel, on, L = reduce(x, F, S, base)
    # The LP separates exactly where debt settles at an annual boundary
    # and at least one adjacent block is omitted (hence no stock/ramp link).
    cuts = np.flatnonzero((sel % 8760 == 0) & (~on | ~np.r_[False, on[:-1]]))
    cuts = np.r_[cuts, len(sel)]
    assert cuts[0] == 0
    pieces = [solve(x, F, S, sel[i:j], on[i:j], L[i:j], P) for i, j in zip(cuts, cuts[1:])]
    return (
        sum(c[0] for c in pieces),
        sum(c[1] for c in pieces),
        np.hstack([c[2] for c in pieces]),
        sel,
    )


def solve(x, F, S, sel, on, L, P):
    n = len(sel)
    # b,d,y,e,a = closing buffer, closing debt, integrated response, emergency, activation
    I = sp.eye(n, format="csr")
    D = I - sp.diags(np.ones(n - 1), -1, (n, n))
    first = on & np.r_[True, ~on[:-1]]
    # At a restart after an omitted stretch, permit up to F starting mass,
    # allow free sales and constrain the maximum withdrawal to 5.6.
    reset = first & (sel > 0)
    DR = sp.diags((on & ~reset) * 1.0) @ D
    consecutive = np.where(on & ~first)[0]
    Y = D[consecutive]
    c = np.repeat([0.0, 0.0, 0.0, 14.0, 0.5], n)
    U = sp.bmat(
        [
            [D, 0 * I, -I, -I, None],
            [None, None, I, None, -I],
            [None, None, Y, None, None],
            [None, None, -Y, None, None],
            [DR, None, None, None, None],
            [-DR, None, None, None, None],
            [None, None, -I, -I, None],
        ],
        format="csr",
    )
    # Omit the stock balance in aggregated hours; b there is a dummy zero.
    w = np.r_[
        np.where(on, x[sel] + F * reset, 1.2),
        np.zeros(n),
        np.repeat([0.05, 0.075], len(consecutive)),
        np.repeat(5.6, 2 * n),
        np.where(on, x[sel] + 5.6, 1.2),
    ]
    A = sp.hstack([sp.csr_matrix((n, n)), D, -I, sp.csr_matrix((n, 2 * n))], format="csr")
    v = np.zeros(n)
    limits = np.column_stack(
        [
            np.r_[np.zeros(2 * n), -S * L, np.zeros(2 * n)],
            np.r_[F * on, np.full(n, 1.2), S * L, np.where(on, P, 0), S * L],
        ]
    )
    limits[n + np.where((sel + L) % 8760 == 0)[0], 1] = 0.0
    limits[2 * n + np.where(on & (sel % 8760 == 0))[0], 1] = min(S, 0.05 * 0.75**2 / 2.0)
    sol = linprog(
        c, A_ub=U, b_ub=w, A_eq=A, b_eq=v, bounds=limits, method="highs", options={"threads": 1}
    )
    assert sol.success, sol.message
    assert max(np.max(U @ sol.x - w), np.max(abs(A @ sol.x - v))) < 1.0e-6
    assert max(np.max(sol.x - limits[:, 1]), np.max(limits[:, 0] - sol.x)) < 1e-6
    # A primal objective alone would not certify a lower bound for this
    # minimization. Bound the Lagrangian residual over the finite box explicitly.
    dual_eq = sol.eqlin.marginals
    dual_ub = np.minimum(0.0, sol.ineqlin.marginals)
    residual = c - A.T @ dual_eq - U.T @ dual_ub
    lower = (
        dual_ub @ w
        + dual_eq @ v
        + np.minimum(residual * limits[:, 0], residual * limits[:, 1]).sum()
    )
    assert -1e-7 <= sol.fun - lower < 1e-4
    return min(sol.fun, lower), sol.fun - lower, sol.x.reshape((5, n)), sel
