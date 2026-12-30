"""Decision uncertainty and safety margins for the historical peak screen."""

import os

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
from pathlib import Path
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
root = out.parent
N = 10000
tol = 1e-7
RNG = 95461
grids = ["w", "net", "H"]
xcols = ["S", "X", "target"]
info = grids + ["seed", "year"] + xcols
flow = ["backup", "supplement", "spill", "injected", "act", "square", "peak_residual"]


def load():
    files = sorted((root / "value/raw").glob("lag_*.csv"))
    a = pd.concat([pd.read_csv(f, usecols=(info + flow)[1:]) for f in files], ignore_index=True)
    a = a.loc[a.H <= 4].assign(w=15.0)
    z = [a] + [a.loc[a.S == 0].assign(w=w) for w in [5, 7.5, 10, 20]]
    for f in sorted((root / "firm/raw").glob("*.npz")):
        with np.load(f) as d:
            z.append(pd.DataFrame(d["data"], columns=d["cols"])[info + flow])
    allplans = pd.concat(z, ignore_index=True)
    for c in ["S", "X"]:
        allplans[c] = allplans[c].round(8)
    assert allplans.shape[0] == 997500 and not allplans.duplicated(info).any()
    allplans["cost"] = (
        1000
        * (
            5 * allplans.backup
            + allplans.w * allplans.supplement
            - allplans.spill
            + 0.4 * allplans.injected
            + 0.5 * allplans.act
        )
        + 500 * allplans.square
        + 100 * allplans.S
        + 530.629 * allplans.X
    )
    return allplans[info + ["cost", "peak_residual"]]


def weights():
    rng = np.random.default_rng(RNG)
    eq = np.eye(5)[rng.integers(0, 5, (N, 5))].sum(axis=1)

    def block(l):
        years = (rng.integers(0, 5 * l, (N, 5, 1)) + np.arange(l)) % (5 * l)
        yc = np.eye(5 * l)[years].sum(axis=(1, 2))
        counts = (yc[:, :, None] * eq[:, None, :]).reshape(N, -1)
        assert np.all(counts.sum(1) == 25 * l)
        return counts / (25 * l)

    return block(2), block(3)


def decisions(s, x, target, mu, nu, mx, my, P, margin):
    available = mx <= P - margin + tol
    if not np.any(available):
        return dict(status="empty", nplan=0)
    fixed = available & (s == 0)
    j = np.argmin(np.where(available, mu, np.inf))
    sel = dict(
        nplan=available.sum(),
        S=s[j],
        X=x[j],
        theta=target[j],
        peak_fit=mx[j],
        peak_test=my[j],
        ok=my[j] <= P + tol,
    )
    if not np.any(fixed):
        return dict(status="onlyflex", **sel)
    i = np.argmin(np.where(fixed, mu, np.inf))
    gap = nu[i] - nu[j]
    good = max(my[j], my[i]) <= P + tol
    status = "breach" if not good else ("fixed" if s[j] == 0 else ("gain" if gap > 0 else "loss"))
    return dict(
        status=status,
        **sel,
        base_X=x[i],
        base_target=target[i],
        base_peak=my[i],
        gain=gap if good else np.nan,
        selected_bill=nu[j] if good else np.nan,
        base_bill=nu[i] if good else np.nan,
    )


def bootstrap(s, x, target, cost, peaks, fw, tw, price, net, H, caps):
    fit = fw @ cost[:50]
    test = tw @ cost[50:]
    r = np.arange(N)
    for P in caps:
        af = fw @ ((peaks[:50] > P + tol) * 1.0) == 0
        ff = af & (s == 0)
        j = np.argmin(np.where(af, fit, np.inf), axis=1)
        i = np.argmin(np.where(ff, fit, np.inf), axis=1)
        offered = af.any(1)
        comp = ff.any(1)
        # Evaluate the two policies on the paired resample, without choosing again.
        passes = tw @ ((peaks[50:] > P + tol) * 1.0) == 0
        good = comp & passes[r, i] & passes[r, j]
        saved = test[r, i] - test[r, j]
        delta = saved[good]
        qs = np.quantile(delta, [0.025, 0.5, 0.975]) if len(delta) else np.full(3, np.nan)
        series = dict(w=price, net=net, H=H, cap=P)
        stats = dict(
            **series,
            draws=N,
            empty=(~offered).sum(),
            onlyflex=(offered & ~comp).sum(),
            breach=(comp & ~good).sum(),
            valid=good.sum(),
            fixed=(good & (s[j] == 0)).sum(),
            gain=(good & (saved > 0)).sum(),
            loss=(good & (saved < 0)).sum(),
            lo=qs[0],
            median=qs[1],
            hi=qs[2],
            mean=delta.mean() if len(delta) else np.nan,
        )
        # Attribution on the exact target of each selected contract, benchmark
        # measured without rights on this same target (not reselected).
        idx = {target[k]: k for k in np.flatnonzero((s == 0) & (x == 0))}
        same = np.array([idx[v] for v in target[j]])
        include = good & af[r, same] & passes[r, same] & (x[j] == 0) & (x[i] == 0)
        direct = (test[r, same] - test[r, j])[include]
        split = (target[i] != target[j]) & include
        assert np.allclose((test[r, i] - test[r, same])[include] + direct, saved[include])
        l, m, h = np.quantile(direct, [0.025, 0.5, 0.975]) if len(direct) else (np.nan,) * 3
        stats.update(
            n_same=len(direct), target_changed=split.sum(), same_lo=l, same_median=m, same_hi=h
        )
        freq = [
            dict(
                **series,
                S=S,
                n_selected=((s[j] == S) & offered).sum(),
                n_valid=((s[j] == S) & good).sum(),
            )
            for S in np.unique(s)
        ]
        assert (
            sum(x["n_selected"] for x in freq) == offered.sum()
            and sum(x["n_valid"] for x in freq) == good.sum()
        )
        yield stats, freq


def run():
    fw, tw = weights()
    results = []
    sims = []
    freq = []
    loo = []
    official = pd.read_csv(root / "firm/decision.csv")
    annual = load()
    for (w, n, H), df in annual.groupby(grids):
        d = df.sort_values(["year", "seed"] + xcols)
        opts = d[xcols].to_numpy().reshape(125, 266, 3)
        assert np.all(opts == opts[0])
        s, x, theta = opts[0].T
        cost = d.cost.to_numpy().reshape(125, 266)
        peaks = d.peak_residual.to_numpy().reshape(125, 266)
        assert np.array_equal(np.sort(d.year.unique()), np.arange(1992, 2017))
        assert d.groupby(["year", "seed"]).size().eq(266).all()
        pair = (cost[:50].mean(0), cost[50:].mean(0), peaks[:50].max(0), peaks[50:].max(0))
        for P in sorted(official.cap.unique()):
            for m in [0.0, 0.1, 0.2, 0.4, 0.6]:
                result = decisions(s, x, theta, *pair, P, m)
                results.append(dict(w=w, net=n, H=H, cap=P, margin=m, **result))
        if w in [15, 5]:
            for y in range(1992, 2002):
                keep = (d.year.to_numpy().reshape(125, 266)[:, 0] < 2002) & (
                    d.year.to_numpy().reshape(125, 266)[:, 0] != y
                )
                decision = decisions(
                    s, x, theta, cost[keep].mean(0), pair[1], peaks[keep].max(0), pair[3], 5.6, 0
                )
                loo.append(dict(w=w, net=n, H=H, drop=y, **decision))
            for stats, f in bootstrap(
                s, x, theta, cost, peaks, fw, tw, w, n, H, [3.375, 5.0, 5.25, 5.6]
            ):
                sims.append(stats)
                freq.extend(f)
    cells = pd.DataFrame(results)
    original = cells[cells.margin == 0]
    ref = official.merge(original, on=grids + ["cap"], validate="one_to_one", suffixes=("_ref", ""))
    assert len(ref) == 330 and ref.status_ref.eq(ref.status).all()
    for c in [
        "nplan",
        "S",
        "X",
        "theta",
        "peak_fit",
        "peak_test",
        "base_X",
        "base_target",
        "base_peak",
        "gain",
    ]:
        np.testing.assert_allclose(ref[c + "_ref"], ref[c], atol=1e-6, equal_nan=True)
    cells.to_csv(out / "margins.csv", index=False)
    summary = cells.groupby(["margin", "status"]).size().unstack(fill_value=0)
    summary["valid"] = summary["fixed"] + summary["gain"] + summary["loss"]
    summary["original_valid_lost"] = 0
    summary["original_breaches_avoided"] = 0
    summary["paired_n"] = 0
    summary["paired_min_gain_diff"] = np.nan
    summary["paired_mean_gain_diff"] = np.nan
    for m, g in cells.groupby("margin"):
        k = g.merge(original, on=grids + ["cap"], suffixes=("", "_base"))
        summary.loc[m, "original_valid_lost"] = (k.gain_base.notna() & k.gain.isna()).sum()
        summary.loc[m, "original_breaches_avoided"] = (
            (k.status_base == "breach") & k.gain.notna()
        ).sum()
        delta = (k.gain - k.gain_base).dropna()
        summary.loc[m, "paired_n"] = len(delta)
        summary.loc[m, "paired_min_gain_diff"] = delta.min()
        summary.loc[m, "paired_mean_gain_diff"] = delta.mean()
        extra = (k.selected_bill - k.selected_bill_base).dropna()
        summary.loc[m, "mean_paired_extra_cost"] = extra.mean()
        summary.loc[m, "max_paired_extra_cost"] = extra.max()
        summary.loc[m, "new_abstentions"] = (
            k.status_base.eq("breach") & k.status.eq("empty")
        ).sum()
    summary.to_csv(out / "margin_summary.csv")
    print(summary.to_string())
    pd.DataFrame(loo).to_csv(out / "leave_year.csv", index=False)
    b = pd.DataFrame(sims)
    b.to_csv(out / "uncertainty.csv", index=False)
    pd.DataFrame(freq).to_csv(out / "selection_rate.csv", index=False)
    print(
        b.query("cap==5.6 or (cap==5.25 and H==2 and net==240 and w==15)")
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
