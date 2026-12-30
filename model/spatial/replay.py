"""Comparison across three representations of the German grid. See README.md."""

from pathlib import Path
from types import SimpleNamespace
import os, sys

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
from multiprocessing import Pool
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "secure"))
from choices import annual, profile, calc, menu, order, seeds

offers = menu[order]
assert offers.shape == (266, 3)
networks = [240, 635, 120]
eps = 1e-7
caps = [4, 4.5, 5, 5.25, 5.6]


def window(z, first, last):
    left = 8760 * (first - 2010)
    right = 8760 * (last - 2009)
    years = np.arange(first, last + 1)
    pro = z.pro[left:right]
    # In the parent record fc[0] is the issue at t=-2. For a subrecord
    # beginning at L the corresponding first issue is fc[L], not fc[L+2].
    fc = z.fc[left : right + 2]
    assert len(pro) == 8760 * len(years) and fc.shape == (len(pro) + 2, 5)
    return SimpleNamespace(pro=pro, fc=fc, years=years, n=len(pro))


def account(z, P, H, option):
    theta, S, X = option
    data = calc(z, H, theta, S, X, P, 15, user=1.0)
    assert data[:, 7].max() <= P + eps and data[:, 13].sum() == 0
    return np.column_stack(
        [annual(data, S, X, 15), data[:, 7], data[:, 1], data[:, 0], data[:, 2], data[:, 3]]
    )


def selection_run(key):
    n, s = key
    z = window(profile(n, s, 2010), 2010, 2012)
    values = np.stack([account(z, 5.25, 2, opt) for opt in offers])
    print("selection", n, s, flush=True)
    return values


def choose(pool):
    a = pool.map(selection_run, [(n, s) for n in networks for s in sorted(seeds)], chunksize=1)
    tables = []
    choices = []
    for k, n in enumerate(networks):
        t = np.stack(a[5 * k : 5 * k + 5])
        tab = pd.DataFrame(offers, columns=["target", "S", "X"])
        tab.insert(0, "net", n)
        tab["mean_cost"] = t[:, :, :, 0].mean(axis=(0, 2))
        tab["peak"] = t[:, :, :, 1].max(axis=(0, 2))
        tab["mean_emergency"] = t[:, :, :, 2].mean(axis=(0, 2))
        ii = tab[tab.S == 0].mean_cost.idxmin()
        jj = tab.mean_cost.idxmin()
        tab["best_fixed"] = tab.index == ii
        tab["best_any"] = tab.index == jj
        choices.append((n, tuple(offers[ii]), tuple(offers[jj])))
        tables.append(tab)
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(here / "selection.csv", index=False)
    print(choices, flush=True)
    return choices


if __name__ == "__main__" and "select" in sys.argv:
    with Pool(min(2, int(os.environ.get("H2_JOBS", "4")))) as pool:
        choose(pool)
    sys.exit(0)


def old_contracts():
    parents = pd.read_csv(here.parent / "fullcredit/final.csv")
    old = parents[(parents.net == 240) & (parents.w == 15) & parents.P.isin(caps)]
    assert len(old) == 15 and old.eligible.eq(len(offers)).all()
    res = []
    for r in old.itertuples():
        b = (r.fixedtheta, r.fixedS, r.fixedX)
        f = (r.plantheta, r.planS, r.planX)
        res.append((r.P, r.H, "selected", 240, b, f))
        if r.P == 5.25 and r.H == 2:
            assert f[0] == b[0] == 0.7875 and f[1] == 75 and f[2] == 0
            res.append((r.P, r.H, "alternative", 240, b, (f[0], 100.0, 0.0)))
    return res


def replay(key):
    n, s, matrix = key
    z = profile(n, s, 2010)
    assert z.n == 70080
    test = window(z, 2014, 2017)
    rows = []
    for zz, plans in [(z, old_contracts()), (test, matrix)]:
        cache = {}

        def apply(P, H, k):
            if (P, H, k) not in cache:
                cache[P, H, k] = account(zz, P, H, k)
            return cache[P, H, k]

        for P, H, label, source, b, f in plans:
            x, y = apply(P, H, b), apply(P, H, f)
            assert b[2] == f[2] == 0
            same = apply(P, H, (f[0], 0.0, 0.0))
            assert np.allclose(
                (x[:, 0] - same[:, 0]) + (same[:, 0] - y[:, 0]), x[:, 0] - y[:, 0], atol=1e-6
            )
            for yy, r, u in zip(zz.years, x, y):
                rows.append(
                    dict(
                        start=zz.years[0],
                        case=label,
                        origin=source,
                        net=n,
                        seed=s,
                        year=yy,
                        P=P,
                        H=H,
                        fixed_target=b[0],
                        fixed_X=b[2],
                        target=f[0],
                        S=f[1],
                        X=f[2],
                        fixed_cost=r[0],
                        cost=u[0],
                        gain=r[0] - u[0],
                        change_target=r[0] - same[yy - zz.years[0], 0],
                        same_target=same[yy - zz.years[0], 0] - u[0],
                        fixed_peak=r[1],
                        peak=u[1],
                        fixed_emergency=r[2],
                        emergency=u[2],
                        fixed_regular=r[3],
                        regular=u[3],
                        fixed_sales=r[4],
                        sales=u[4],
                        fixed_injection=r[5],
                        injection=u[5],
                    )
                )
    return pd.DataFrame(rows)


def run_replay(pool, selected):
    matrix = [(5.25, 2, "short", int(n), b, f) for n, b, f in selected]
    matrix += [
        (P, H, "legacy" if label == "selected" else "alt100", origin, b, f)
        for P, H, label, origin, b, f in old_contracts()
        if P == 5.25 and H == 2
    ]
    x = pd.concat(
        pool.map(replay, [(n, s, matrix) for n in networks for s in sorted(seeds)], chunksize=1),
        ignore_index=True,
    )
    groups = "start case origin net P H fixed_target fixed_X target S X".split()
    t = x.groupby(groups)
    means = t[
        [
            "fixed_cost",
            "cost",
            "gain",
            "change_target",
            "same_target",
            "fixed_emergency",
            "emergency",
            "fixed_regular",
            "regular",
            "fixed_sales",
            "sales",
            "fixed_injection",
            "injection",
        ]
    ].mean()
    peaks = t[["fixed_peak", "peak"]].max()
    result = (
        means.join(peaks)
        .join(
            t.gain.agg(
                n="size", losses=lambda v: (v < -1e-6).sum(), wins=lambda v: (v > 1e-6).sum()
            )
        )
        .reset_index()
    )
    assert (peaks.max(axis=1).to_numpy() <= result.P.to_numpy() + eps).all()
    assert len(result) == 16 * 3 + 5 * 3
    assert len(x) == 16 * 3 * 40 + 5 * 3 * 20
    x.to_csv(here / "annual.csv", index=False)
    result.to_csv(here / "comparison.csv", index=False)
    print(
        result.loc[(result.P == 5.25) & (result.H == 2), groups + ["gain", "peak", "wins", "n"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    with Pool(min(2, int(os.environ.get("H2_JOBS", "4")))) as pool:
        if "replay" in sys.argv:
            table = pd.read_csv(here / "selection.csv", float_precision="round_trip")
            selected = []
            for n in networks:
                d = table[table.net == n]
                extract = lambda col: tuple(d[d[col]][["target", "S", "X"]].values[0])
                selected.append((n, extract("best_fixed"), extract("best_any")))
        else:
            selected = choose(pool)
        run_replay(pool, selected)
