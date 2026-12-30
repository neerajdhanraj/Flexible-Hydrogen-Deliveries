"""Reference service, Lingen headroom and nodal renewable matching (GW)."""

import highspy as hp
import numpy as np
import pandas as pd
from power import DATA as D
from scipy import sparse as sp


def grid(n):
    b = pd.read_csv(D / f"nodes{n}.csv")
    l = pd.read_csv(D / f"branches{n}.csv")
    near = lambda x, y: int((((b.x - x) * 70) ** 2 + ((b.y - y) * 111) ** 2).idxmin())
    # Northern landfall near Flensburg; Baltic converter near Bentwisch.
    land = [near(9.38, 54.77), near(12.2, 54.12)]
    fr = np.r_[land, n]
    to = np.r_[n, n + 1, n + 1]
    B = sp.eye(n, format="csr")
    C = B[l.i] - B[l.j]
    F = sp.diags(l.B.values) @ C[:, 1:]
    tie = sp.csc_matrix(
        (np.r_[np.ones(3), -np.ones(3)], (np.r_[fr, to], np.tile(np.arange(3), 2))),
        shape=(n + 2, 3),
    )
    P = sp.hstack([sp.vstack([C.T @ F, sp.csr_matrix((2, n - 1))]), tie], format="csr")
    A = sp.block_diag((F, sp.eye(3)), format="csr")
    return b, P, A, l.K.to_numpy()


def model(matrix, lower, upper, c):
    m = hp.Highs()
    m.silent()
    m.setOptionValue("threads", 1)
    for name in ["primal_feasibility_tolerance", "dual_feasibility_tolerance"]:
        m.setOptionValue(name, 1e-8)
    a = matrix.tocsr()
    m.addVars(len(c), lower, upper)
    m.changeColsCost(len(c), np.arange(len(c), dtype=np.int32), c)
    m.addRows(
        a.shape[0], np.zeros(a.shape[0]), np.zeros(a.shape[0]), a.nnz, a.indptr, a.indices, a.data
    )
    return m


def problems(b, P, A, K):
    N, Q = P.shape
    ix = int((((b.x - 7.32) * 70) ** 2 + ((b.y - 52.48) * 111) ** 2).idxmin())
    e = sp.eye(N, format="csr")[:, [ix]]
    minus = -sp.eye(N, format="csr")
    zeros = np.zeros(Q)
    lo = np.full(Q, -np.inf)
    ref = model(
        sp.bmat([[P, minus], [A, None]], format="csr"),
        np.r_[lo, np.zeros(N)],
        np.r_[-lo, np.ones(N)],
        np.r_[zeros, np.ones(N)],
    )
    flex = model(
        sp.bmat([[P, e], [A, None]], format="csr"),
        np.r_[lo, 0],
        np.r_[-lo, 0.3063],
        np.r_[zeros, -1],
    )
    # Pz + e*x = generation + permitted shedding - load.
    # Pz + e*x - w >= -load enforces actual dispatch of the attributed generation w.
    # Upper bound needs a separate row, w may not be double counted.
    matched = model(
        sp.bmat(
            [
                [P, e, minus],
                [A, None, None],
                [P, e, None],
                [None, sp.csr_matrix([[-1.0]]), sp.csr_matrix(np.ones((1, N)))],
            ],
            format="csr",
        ),
        np.r_[lo, 0, np.zeros(N)],
        np.r_[-lo, 0.3063, np.ones(N)],
        np.r_[zeros, -1, np.zeros(N)],
    )
    return ix, ref, flex, matched


def exact(m, l, u):
    m.changeRowsBounds(len(l), np.arange(len(l), dtype=np.int32), l, u)
    m.run()
    if m.getModelStatus() != hp.HighsModelStatus.kOptimal:
        m.clearSolver()
        m.setOptionValue("primal_feasibility_tolerance", 1e-7)
        m.setOptionValue("dual_feasibility_tolerance", 1e-7)
        m.setOptionValue("presolve", "off")
        m.run()
        m.setOptionValue("presolve", "choose")
        m.setOptionValue("primal_feasibility_tolerance", 1e-8)
        m.setOptionValue("dual_feasibility_tolerance", 1e-8)
    if m.getModelStatus() != hp.HighsModelStatus.kOptimal:
        raise ArithmeticError(m.getModelStatus())
    return m.getObjectiveValue()


def dispatch(n, L, G, cap, portfolios):
    b, P, A, K = grid(n)
    N, Q = P.shape
    _ix, ref, flex, match = problems(b, P, A, K)
    a = np.zeros((len(L), 3 + 2 * len(portfolios)))
    low = np.r_[np.zeros(N), -K, np.zeros(3)]
    upp = -low.copy()
    cols = np.arange(Q, Q + N, dtype=np.int32)
    lb = np.zeros(N)
    jointL = np.r_[low, np.full(N, -np.inf), 0.0]
    jointU = np.r_[np.full(N, np.inf), upp[N:], np.zeros(N), np.inf]
    err = 0
    for i in range(len(L)):
        low[:N] = -L[i]
        upp[:N] = G[i] - L[i]
        low[-3:] = -cap[i, :3]
        upp[-3:] = cap[i, 3:]
        ref.changeColsBounds(N, cols, lb, L[i])
        ens = exact(ref, low, upp)
        if ens > 1e-9:
            upp[:N] += np.asarray(ref.getSolution().col_value)[Q:]
        h = max(0, -exact(flex, low, upp))
        v = np.asarray(flex.getSolution().row_value)
        supplied = np.minimum(G[i], v[:N] + L[i])
        err = max(err, np.max(low - v), np.max(v - upp))
        a[i, :3] = ens, h, supplied.sum()
        for j, profile in enumerate(portfolios):
            r = profile[i]
            bound = min(r.sum(), h)
            # The unconstrained solution can be scaled with its base dispatch
            # only when renewable assignments remain available. Otherwise re-solve.
            if h <= 1e-10 or np.minimum(supplied, r).sum() >= h - 1e-9:
                result = h
            else:
                jointL[: len(low)] = low
                jointU[N : len(upp)] = upp[N:]
                jointU[len(upp) : -1] = upp[:N]
                match.changeColsBounds(N, cols + 1, lb, r)
                result = max(0, -exact(match, jointL, jointU))
                if i % 24 == 0:
                    w = np.array(match.getSolution().row_value)
                    err = max(err, np.max(jointL - w), np.max(w - jointU))
            assert -1e-7 <= result <= bound + 2e-7
            a[i, 3 + 2 * j : 5 + 2 * j] = r.sum(), min(result, bound)
    assert err < 2e-6
    return a
