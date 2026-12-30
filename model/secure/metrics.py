from assess import *


def summary(task):
    P, H, n, w = task
    file = p / f"eval/{P:g}_{H}_{n}_{w}.npz"
    if not file.exists():
        return None, None
    a = np.load(file)
    vec, oi, use, idx = a["vals"], a["oi"], a["use"], a["draws"]
    f, S, X = menu[order][use].T
    i, j, k = np.searchsorted(use, oi)
    actual = annual(vec, S[:, None, None], X[:, None, None], w)
    mu = actual.mean(axis=(1, 2))
    g = choose(task)
    assert g["planS"] == S[j] and g["fixedtheta"] == f[i]
    lo, hi = (
        np.zeros(2)
        if i == j
        else np.quantile(later @ (actual[i] - actual[j]).ravel(), [0.025, 0.975])
    )
    g.update(gain=mu[i] - mu[j], common=mu[k] - mu[j], lo=lo, hi=hi)
    for name, y in [("base", i), ("opt", j)]:
        g[name + "cost"] = mu[y]
        g[name + "peak"] = vec[y, :, :, 7].max()
        for v, jj in zip(
            ["reg", "em", "sales", "inject", "edits", "add", "cut"], [0, 1, 2, 3, 14, 15, 16]
        ):
            g[name + v] = vec[y, :, :, jj].mean()
    neutral = actual + 1000 * (vec[..., 2] - vec[..., 0] - vec[..., 1])
    # subtract credit for common production; matched differences remove this term
    diff = neutral[i] - neutral[j]
    assert abs(diff.mean() - g["gain"]) < 1e-4
    g["lo_adj"], g["hi_adj"] = np.quantile(later @ diff.ravel(), [0.025, 0.975])
    g["wins"] = int(sum(diff.mean(1) > 1e-6))
    if idx.size:
        ii, jj, kk = np.searchsorted(use, idx)
        perf = later @ actual.reshape(len(f), -1).T
        ix = np.arange(len(later))
        gain = perf[ix, ii] - perf[ix, jj]
        same = perf[ix, kk] - perf[ix, jj]
        g.update(
            blo=np.quantile(gain, 0.025),
            bhi=np.quantile(gain, 0.975),
            median=np.median(gain),
            fixed=sum(S[jj] == 0),
            loss=sum(gain < -1e-6),
            freq=sum(S[jj] == S[j]),
            sameLo=np.quantile(same, 0.025),
            sameHi=np.quantile(same, 0.975),
        )
        # selections stay those of the booking decision; adjust annual accounting for evaluation
        val = later @ neutral.reshape(len(f), -1).T
        g["lowNeutral"], g["highNeutral"] = np.quantile(val[ix, ii] - val[ix, jj], [0.025, 0.975])
        g["lossNeutral"] = sum(val[ix, ii] - val[ix, jj] < -1.0e-6)
    return g, actual


if __name__ == "__main__":
    vals = []
    for t in listings():
        g, _ = summary(t)
        if g:
            vals.append(g)
    results = pd.DataFrame(vals)
    results.to_csv(p / "final.csv", index=False)
    print(
        results[
            [
                "net",
                "H",
                "w",
                "P",
                "fixedtheta",
                "plantheta",
                "planS",
                "planX",
                "gain",
                "common",
                "optpeak",
                "optreg",
                "optadd",
                "optcut",
                "fee",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
