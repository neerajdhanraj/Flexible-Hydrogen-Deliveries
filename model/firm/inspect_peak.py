"""Identify the peak emergency purchase under the selected contract."""

from price_sweep import *
import pandas as pd

ref = pd.read_csv(p / "decision.csv").query("w==15 and cap==5.6")


def sub(task):
    n, s, yr = task
    z = d.profile(n, s, yr)
    peaks = []
    for a in ref[ref.net.eq(n)].itertuples():
        for kind in ["fixed", "best"]:
            S, f = (a.S, a.theta) if kind == "best" else (0, a.base_target)
            A, M = d.backup.calc(z, H=a.H, target=f, S=S, details=True, **d.terms)
            cav, Y, B, q, L, e, D, sq, E, nextq = M.T
            prev = np.r_[0, B[:-1]]
            lo = np.maximum(prev - 5.6, 0)
            u = np.minimum.reduce(
                [prev + 5.6, np.full(z.n, a.H * d.h), 5.6 * np.arange(z.n - 1, -1, -1)]
            )
            raw = prev + z.pro + Y - d.h - cav + q
            np.testing.assert_allclose(np.clip(raw, lo, u), B, atol=1.0e-9)
            np.testing.assert_allclose(E, np.maximum(lo - raw, 0), atol=1.0e-9)
            k = int(E.argmax())
            idx = z.years[k // 8760]
            peaks.append(
                [
                    n,
                    s,
                    a.H,
                    kind,
                    S,
                    f,
                    idx,
                    k % 8760,
                    prev[k],
                    cav[k],
                    z.pro[k],
                    q[k],
                    Y[k],
                    E[k],
                    e[k - 1],
                    D[k - 1],
                    Y[k - 1],
                    z.forecast["conditional"][k, 2],
                ]
            )
    return peaks


if __name__ == "__main__":
    with Pool(int(sys.argv[1])) as pool:
        cases = pool.map(sub, [(n, s, 2002) for n in [240, 120] for s in d.seeds])
    columns = (
        "net seed H kind S f year hour stock injection production regular "
        "response residual prev_end prev_debt prev_response forecast"
    ).split()
    pd.DataFrame(sum(cases, []), columns=columns).to_csv(p / "peak.csv", index=False)
