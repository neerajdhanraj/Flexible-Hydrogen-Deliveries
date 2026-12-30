import os

"""Vary reservation-only charges analytically. Re-dispatch each physical scenario."""
from purchase import *


def case(i):
    a = np.stack([np.load(here / f"run/{i}_{s}.npz")["out"] for s in sorted(seeds)], axis=1)
    shape = cases[i]
    f, S, X = options.T
    base = annual(a, S[:, None, None], X[:, None, None], 15).mean(axis=(1, 2)) - 100 * S
    fixed = np.argmin(np.where(S == 0, base, np.inf))
    # Adjacent intersections of the lower envelope.
    rates = np.unique(S)
    frontier = np.array([np.argmin(np.where(S == x, base, np.inf)) for x in rates])

    def pick(fee, setup=0):
        return (base + fee * S + setup * (S > 0)).argmin()

    offers = []
    for j in frontier:
        lo = max([0.0] + [(base[j] - base[k]) / (S[k] - S[j]) for k in frontier if S[k] > S[j]])
        hi = min([np.inf] + [(base[k] - base[j]) / (S[j] - S[k]) for k in frontier if S[k] < S[j]])
        if hi > lo:
            offers.append(
                dict(
                    case=i, S=S[j], low=lo, high=hi, theta=f[j], X=X[j], annual_without_fee=base[j]
                )
            )
    rows = []
    for fee in (0, 50, 70, 100, 125, 150, 200, 250, 300, 400, 450, 500):
        j = pick(fee)
        rows.append((j, fee, 0))
    for setup in [5000, 10000, 12500, 15000]:
        rows.append((pick(100, setup), 100, setup))
    use = sorted(set([fixed] + [r[0] for r in rows] + [j for j in frontier if S[j] in (75, 100)]))

    def price(y):
        v = {}
        for s in sorted(seeds) if y != 2018 else range(501, 506):
            z = profile(240, s, y)
            for j in use:
                v.setdefault(j, []).append(solve(z, options[j], shape))
        return {j: annual(np.array(a), S[j], X[j], 15).mean() - 100 * S[j] for j, a in v.items()}

    va = price(2002)
    vr = price(2018)

    def data(j, fee, setup):
        charge = fee * S[j] + setup * (S[j] > 0)
        return dict(
            case=i,
            delay=shape[0],
            up=shape[1],
            down=shape[2],
            fee=fee,
            setup=setup,
            S=S[j],
            target=f[j],
            X=X[j],
            fixed_target=f[fixed],
            fixedX=X[fixed],
            selection=base[fixed] - base[j] - charge,
            gain=va[fixed] - va[j] - charge,
            transfer=vr[fixed] - vr[j] - charge,
        )

    return [data(*r) for r in rows], offers, [data(j, 100, 0) for j in frontier if j in use]


if __name__ == "__main__":
    with Pool(min(3, int(os.environ.get("H2_JOBS", "4")))) as pool:
        r = pool.map(case, range(len(cases)))
    for n, a in enumerate(["selection", "envelope", "contrast"]):
        d = pd.DataFrame([x for y in r for x in y[n]])
        d.to_csv(here / (a + ".csv"), index=False)
        if n == 0:
            print(
                d[((d.fee == 100) & (d.setup == 0)) | (d.case == 0)].round(3).to_string(index=False)
            )
        if n == 1:
            print(d[d.case == 0].round(4).to_string(index=False))
