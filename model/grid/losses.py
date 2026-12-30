"""Hourly DC dispatch with conservative secants over the 120-node corridors."""

import highspy as hp
import numpy as np
import pandas as pd
from dispatch import grid, model
from power import DATA
from scipy import sparse as sp


def network(k=2):
    b, P, A, K = grid(120)
    c = pd.read_csv(DATA / "coefficients.csv")
    q = c.q.values
    site = int((((b.x - 7.32) * 70) ** 2 + ((b.y - 52.48) * 111) ** 2).idxmin())
    assert site == 65
    charge = np.zeros(P.shape[0])
    charge[site] = 1.0
    n, p = P.shape
    m = len(c)
    D = sp.eye(n, format="csr")
    C = (D[c.i] + D[c.j]).T / 2
    F = A[:m]
    # bounds on transfer measured at the mid-line flow; ensure both
    # sending ends respect the ratings including half the loss.
    # Tighter rated limit solves |F|+.5 q |F|²<=K.
    J = 2 * K / (1 + np.sqrt(1 + 2 * K * q))
    pieces = []
    lim = []
    for i in range(k):
        a, b = J * i / k, J * (i + 1) / k
        S = sp.diags(q * (a + b)) @ F
        for sign in [-1, 1]:
            pieces.append(sp.hstack([sign * S, -sp.eye(m)]))
            lim.append(q * a * b)
    W = sp.vstack(
        [
            sp.hstack([P, sp.csr_matrix(C.shape)]),
            sp.hstack([P, C]),
            sp.hstack([A, sp.csr_matrix((m + 3, m))]),
            *pieces,
        ],
        format="csr",
    )
    left = np.r_[
        np.zeros(n), np.full(n, -np.inf), -J, -1.78, -0.6, -0.6, np.full(2 * k * m, -np.inf)
    ]
    right = np.r_[np.full(n, np.inf), np.zeros(n), J, 1.5, 0.6, 0.6, np.concatenate(lim)]
    ub = np.r_[np.full(p, np.inf), q * J**2]
    lb = np.r_[np.full(p, -np.inf), np.zeros(m)]
    rows = np.arange(2 * n, dtype=np.int32)

    def init(B, cap, obj, ref=False):
        T = sp.vstack(
            [
                sp.csr_matrix(B.shape) if ref else B,
                B,
                sp.csr_matrix((W.shape[0] - 2 * n, B.shape[1])),
            ]
        )
        Q = sp.hstack([W, T])
        l = model(Q, np.r_[lb, np.zeros(B.shape[1])], np.r_[ub, cap], np.r_[np.zeros(m + p), obj])
        l.changeRowsBounds(len(left), np.arange(len(left), dtype=np.int32), left, right)
        return l

    r = init(-sp.eye(n), np.zeros(n), np.ones(n), True)
    pos = sp.csr_matrix(charge[:, None])
    lo = init(pos, [0.3], [-1])
    # Jointly attributed German renewable production cannot exceed generation
    # at its own node, even under the lowest (zero) active-power losses.
    J1 = sp.vstack(
        [
            sp.hstack([pos, -sp.eye(n)]),
            sp.hstack([pos, sp.csr_matrix((n, n))]),
            sp.csr_matrix((W.shape[0] - 2 * n, n + 1)),
        ]
    )
    J2 = sp.vstack(
        [sp.hstack([W, J1]), sp.csr_matrix(np.r_[np.zeros(p + m), -1.0, np.ones(n)][None, :])]
    )
    matched = model(
        J2,
        np.r_[lb, np.zeros(n + 1)],
        np.r_[ub, 0.3, np.ones(n)],
        np.r_[np.zeros(p + m), -1.0, np.zeros(n)],
    )
    matched.changeRowsBounds(
        len(left) + 1,
        np.arange(len(left) + 1, dtype=np.int32),
        np.r_[left, 0.0],
        np.r_[right, np.inf],
    )
    ids = np.arange(m + p, n + m + p, dtype=np.int32)

    def opt(z):
        z.changeRowsBounds(2 * n, rows, left[: 2 * n], right[: 2 * n])
        z.run()
        if z.getModelStatus() != hp.HighsModelStatus.kOptimal:
            for how, tol in [("simplex", 1e-7), ("ipm", 1e-7), ("simplex", 1e-6)]:
                z.clearSolver()
                z.setOptionValue("primal_feasibility_tolerance", tol)
                z.setOptionValue("dual_feasibility_tolerance", tol)
                z.setOptionValue("solver", how)
                z.setOptionValue("presolve", "off")
                z.run()
                if z.getModelStatus() == hp.HighsModelStatus.kOptimal:
                    break
            z.setOptionValue("solver", "choose")
            z.setOptionValue("primal_feasibility_tolerance", 1e-8)
            z.setOptionValue("dual_feasibility_tolerance", 1e-8)
            z.setOptionValue("presolve", "choose")
        assert z.getModelStatus() == hp.HighsModelStatus.kOptimal, z.getModelStatus()
        return z.getObjectiveValue()

    def run(L, G, portfolio):
        out = np.zeros((len(L), 7))
        g = G - L
        avail = portfolio.sum(1)
        share = np.minimum(1.0, 0.3 / np.maximum(avail, 1e-15))
        whole = portfolio * share[:, None]
        for t in range(len(L)):
            # One common flow that serves no stack, the matched stack and the
            # full stack by adjusting generation at Lingen only. If none is
            # found, solve separate reference, unconstrained and joint models.
            right[n : 2 * n] = g[t]
            right[n + site] -= 0.300
            left[:n] = whole[t] - L[t]
            r.changeColsBounds(n, ids, np.zeros(n), L[t])
            both = opt(r)
            right[n + site] += 0.300
            u = 0.0
            allocation = 0.0
            v = portfolio[t]
            if both < 1e-10:
                h = 0.300
                h2 = min(h, avail[t])
                sol = np.array(r.getSolution().col_value) if t % 24 == 0 else None
                w = whole[t]
            else:
                left[:n] = -L[t]
                u = opt(r)
                if u > 1e-10:
                    allocation = np.array(r.getSolution().col_value)[p + m :]
                    right[n : 2 * n] += allocation
                h = np.clip(-opt(lo), 0, 0.300)
                if h < 1e-9:
                    h2 = 0.0
                    sol = np.array(lo.getSolution().col_value)
                    w = np.zeros(n)
                else:
                    matched.changeColsBounds(n, ids + 1, np.zeros(n), v)
                    h2 = np.clip(-opt(matched), 0, 0.300)
                    sol = np.array(matched.getSolution().col_value)
                    w = sol[m + p + 1 :]
            if h2 > h + 2e-6:
                # A matched solution is also an admissible unconstrained dispatch.
                # On a near-degenerate numerical basis, verify agreement again.
                lo.clearSolver()
                alt = -opt(lo)
                if abs(alt - h) < 1e-4:
                    h = max(h, h2, alt)
            assert -1e-7 <= h2 <= min(h, avail[t]) + 2e-6, (t, h, h2)
            out[t, :4] = max(0, u), h, avail[t], min(h2, h, avail[t])
            if sol is not None:
                x = sol[:p]
                Fval = F @ x
                net = P @ x + charge * h2
                y = q * Fval**2
                a = J / k * np.minimum(k - 1, np.floor(np.abs(Fval) * k / J))
                b = a + J / k
                z = q * (np.abs(Fval) * (a + b) - a * b)
                power = net + L[t] + C @ y
                err = max(
                    0.0,
                    (w - L[t] - net).max(),
                    (power - G[t] - allocation).max(),
                    (np.abs(Fval) + 0.5 * y - K).max(),
                    (y - z).max(),
                    (z - sol[p : p + m]).max(),
                    (w - v).max(),
                    h2 - w.sum(),
                    (-w).max(),
                )
                out[t, 4:] = y.sum(), z.sum(), err
        assert out[:, 6].max() < 2e-6
        return out

    return run
