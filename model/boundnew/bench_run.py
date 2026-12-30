"""Frozen-order comparison under the protective scheduling policy."""

from matched import *
from copy import copy

eps = 1e-7


def runner(P, H, seed, choice):
    z = profile(240, seed, 2002)
    assert np.array_equal(z.years, np.arange(2002, 2017))
    N = len(z.years)
    S = float(choice["planS"])
    Sforced = S == 0
    if Sforced:
        S = 100.0
    f, X = choice["fixedtheta"], choice["fixedX"]
    baseline, d = calc(z, H, f, 0, X, P, w=15, detail=True)
    fixedcost = annual(baseline, 0, X, 15)
    opt = calc(z, H, choice["plantheta"], choice["planS"], choice["planX"], P, w=15)
    assert d.shape == (z.n, 12) and z.n == N * 8760
    assert np.max(baseline[:, 7]) <= P + eps
    test = causal(z, H, 0, d)
    np.testing.assert_allclose(test[:, [0, 3, 6]], d[:, [2, 8, 4]], rtol=0, atol=1e-7)
    r = dict(
        P=P,
        H=H,
        net=240,
        seed=seed,
        eligible=choice["eligible"],
        fixedtheta=f,
        fixedX=X,
        planS=choice["planS"],
        planX=choice["planX"],
        plantheta=choice["plantheta"],
        S=S,
        forced=Sforced,
        emergency_fixed=baseline[:, 1].mean(),
        peak_fixed=baseline[:, 7].max(),
        peak_joint=opt[:, 7].max(),
        breach_joint=int(opt[:, 13].sum()),
        emergency_joint=opt[:, 1].mean(),
    )
    r["saving_joint"] = (
        (fixedcost - annual(opt, choice["planS"], choice["planX"], 15)).mean()
        if not r["breach_joint"]
        else np.nan
    )
    s = S / 1000
    preview = copy(z)
    preview.fc = np.ascontiguousarray(
        np.lib.stride_tricks.sliding_window_view(np.pad(z.pro, (2, 4)), 5)
    )
    np.testing.assert_array_equal(preview.fc[2:, 0], z.pro)
    for mode, zz in [("causal", z), ("preview", preview)]:
        sim = causal(zz, H, s, d)
        e = sim[:, 3]
        r["peak_" + mode] = e.max()
        r["breach_" + mode] = int(np.sum(e > P + eps))
        r["gap_" + mode] = np.maximum(0, e - P).sum()
        r["emergency_" + mode] = e.sum() / N
        r["saving_" + mode] = np.nan
        if r["breach_" + mode] == 0:
            projection(z, H, s, d, sim)
            gain = (
                14000 * (r["emergency_fixed"] - e.sum() / N) - 500 * sim[:, 4:6].sum() / N - 100 * S
            )
            # Independently confirm net accounting against direct emergency & sales payments.
            direct = (
                15000 * (d[:, 8] - e).sum()
                - 1000 * (d[:, 4] - sim[:, 6]).sum()
                - 500 * sim[:, 4:6].sum()
            ) / N - 100 * S
            assert abs(direct - gain) < 0.01
            r["saving_" + mode] = gain
    c, err, lpsol, sel = oracle(z.pro - h - d[:, 0] + d[:, 3], H * h, s, d, P)
    ceiling = 14000 * r["emergency_fixed"] - 1000 * c / N - 100 * S
    assert ceiling >= -100 * S - 1e-4
    for mode in ["causal", "preview"]:
        if not r["breach_" + mode]:
            assert ceiling + 1e-4 >= r["saving_" + mode]
    r.update(
        nblocks=len(sel),
        LP_peak=lpsol[3].max(),
        LP_min_cost=c * 1000 / N,
        LP_dualerr=err * 1000 / N,
        ceiling=ceiling,
    )
    return r


def summarize(frame):
    keys = ["P", "H", "net", "fixedtheta", "fixedX", "planS", "plantheta", "planX", "forced", "S"]
    rows = []
    for key, df in frame.groupby(keys):
        assert len(df) == 5
        row = dict(zip(keys, key))
        for name in df.columns:
            if name in row or name in ["seed"]:
                continue
            if name.startswith(("peak", "LP_peak", "LP_dualerr")):
                row[name] = df[name].max()
            elif name.startswith(("breach", "gap")):
                row[name] = df[name].sum()
            else:
                row[name] = df[name].mean(skipna=False)
        for m in ["causal", "preview", "joint"]:
            assert np.isnan(row["saving_" + m]) == bool(row["breach_" + m])
        rows.append(row)
    return pd.DataFrame(rows)


def run():
    top = []
    for P in [4.0, 5.25]:
        for H in [4, 2]:
            task = (P, H, 240, 15)
            c = choose(task)
            if not c:
                raise RuntimeError(f"Missing training results: {task}")
            print("Selected", P, H, c["planS"], c["plantheta"], c["fixedtheta"], flush=True)
            rows = []
            for seed in seeds:
                t = time.time()
                item = runner(P, H, seed, c)
                rows.append(item)
                print(
                    P,
                    H,
                    seed,
                    round(item["saving_causal"], 1),
                    round(item["saving_preview"], 1),
                    round(item["ceiling"], 1),
                    item["breach_causal"],
                    item["breach_preview"],
                    round(time.time() - t, 1),
                    flush=True,
                )
            tab = pd.DataFrame(rows)
            tab.to_csv(here / f"match_{P:g}_{H}.csv", index=False)
            top.append(tab)
            summary = summarize(pd.concat(top))
            summary.to_csv(here / "summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    run()
