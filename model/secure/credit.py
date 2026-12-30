"""Replay the full-credit selection on all three records for the fixed-order test."""

import choices
from choices import *

choices.p = p.parent / "fullcredit"
if __name__ == "__main__":
    rows = []
    for cap in (4.0, 5.25):
        out = tensor(cap, 2, 240, 15)
        assert out[..., 7].max() <= cap + 1e-7
        f, S, X = menu[order].T
        a = annual(out, S[:, None, None], X[:, None, None], 15).mean((1, 2))
        i = np.where(S == 0, a, np.inf).argmin()
        j = a.argmin()
        print("selection", cap, a[i], a[j], i, j, flush=True)
        for b in [1992, 2002, 2018]:
            arr = []
            for s in sorted(seeds) if b != 2018 else range(501, 506):
                z = profile(240, s, b)
                arr.append([calc(z, 2, f[k], S[k], X[k], cap, 15, user=1.0) for k in [i, j]])
            results = np.stack(arr, axis=2)
            assert results[..., 7].max() <= cap + 1e-7
            costs = annual(results, S[[i, j], None, None], X[[i, j], None, None], 15).mean((1, 2))
            r = dict(
                P=cap,
                b=b,
                base=f[i],
                target=f[j],
                S=S[j],
                X=X[j],
                X0=X[i],
                fixed=costs[0],
                cost=costs[1],
                saving=costs[0] - costs[1],
                peak=results[1, ..., 7].max(),
                regular=results[1, ..., 0].mean(),
                emergency=results[1, ..., 1].mean(),
                extra=results[1, ..., 15].mean(),
                cut=results[1, ..., 16].mean(),
            )
            print(r, flush=True)
            rows.append(r)
    pd.DataFrame(rows).to_csv(p / "credit.csv", index=False)
