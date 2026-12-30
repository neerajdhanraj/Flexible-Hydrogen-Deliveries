"""Refinery service only: allow the guarded supplier to rely on full regular credit."""

from matched import *
from dispatch import rates

H, net, w, eps = 2, 240, 15.0, 1e-7
assert len(rates) == 14 and rates[0] == 0 and max(rates) == 100


def byyear(v):
    return np.asarray(v).reshape(-1, 8760)


def replay(P, f, seed, year, menu):
    z = profile(net, seed, year)
    assert np.array_equal(z.years, np.arange(year, {1992: 2002, 2002: 2017, 2018: 2020}[year]))
    m, d = calc(z, H, f, 0, 0, P, w, detail=True, user=1.0)
    rows = []
    for S in menu:
        y = causal(z, H, S / 1000, d)
        b, debt, cur, e, act, sq, spill = y.T
        if S == 0:
            np.testing.assert_allclose(y[:, [0, 3, 6]], d[:, [2, 8, 4]], rtol=0, atol=1e-7)
        # One isolated loss of production immediately after committing each
        # current command. Opening stocks differ across response rates.
        zero = np.maximum(0, h + d[:, 0] - d[:, 3] - cur - np.minimum(5.6, np.r_[0, b[:-1]]))
        np.testing.assert_allclose(np.maximum(0, zero - z.pro), e, rtol=0, atol=eps)
        # Gross payments for regular and emergency gas, sales, injection,
        # response and additional fuel. The fixed nomination has X=0.
        gross = (
            5000 * d[:, 3]
            + 15000 * e
            - 1000 * spill
            + 400 * np.maximum(d[:, 0], 0)
            + 500 * (act + sq)
        )
        cost = byyear(gross).sum(1) + 100 * S
        if S == 0:
            np.testing.assert_allclose(cost, annual(m, 0, 0, w), rtol=0, atol=1e-5)
        fixed = annual(m, 0, 0, w)
        assert (
            abs(
                (fixed - cost).sum()
                - 14000 * (d[:, 8].sum() - e.sum())
                + 500 * (act.sum() + sq.sum())
                + len(z.years) * 100 * S
            )
            < 0.01
        )
        rows.append(
            pd.DataFrame(
                dict(
                    start=year,
                    seed=seed,
                    year=z.years,
                    S=S,
                    cost=cost,
                    saving=fixed - cost,
                    emergency=byyear(e).sum(1),
                    peak=byyear(e).max(1),
                    breach=byyear(e > P + eps).sum(1),
                    zero_peak=byyear(zero).max(1),
                    zero_breach=byyear(zero > P + eps).sum(1),
                )
            )
        )
    return pd.concat(rows)


def run(P, f, yr, ids, menu):
    a = pd.concat([replay(P, f, seed, yr, menu) for seed in ids], ignore_index=True)
    assert not a.duplicated(["seed", "year", "S"]).any()
    b = a.groupby(["start", "S"], as_index=False).agg(
        n=("year", "size"),
        cost=("cost", "mean"),
        saving=("saving", "mean"),
        emergency=("emergency", "mean"),
        peak=("peak", "max"),
        breach=("breach", "sum"),
        zero_peak=("zero_peak", "max"),
        zero_breach=("zero_breach", "sum"),
    )
    b.loc[b.S == 0, "saving"] = 0.0
    b.loc[b.breach > 0, "saving"] = np.nan
    b["P"] = P
    a["P"] = P
    b["target"] = f
    a["target"] = f
    return a, b


from copy import copy
from selectoffers import conf


def bound(P, f, seed, S):
    z = profile(net, seed, 2002)
    baseline, d = calc(z, H, f, 0, 0, P, w, detail=True, user=1.0)
    assert baseline[:, 7].max() <= P + eps
    N = len(z.years)
    s = S / 1000
    preview = copy(z)
    preview.fc = np.ascontiguousarray(
        np.lib.stride_tricks.sliding_window_view(np.pad(z.pro, (2, 4)), 5)
    )
    np.testing.assert_array_equal(preview.fc[2:, 0], z.pro)
    r = dict(
        P=P,
        target=f,
        S=S,
        seed=seed,
        emergency_fixed=baseline[:, 1].mean(),
        peak_fixed=baseline[:, 7].max(),
    )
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


def benchmark(P, f, S):
    t = pd.DataFrame([bound(P, f, seed, S or 100.0) for seed in seeds])
    t["forced"] = S == 0
    q = (
        t.drop(columns=["seed"])
        .agg(
            {
                k: (
                    "sum"
                    if k.startswith(("breach", "gap"))
                    else "max"
                    if k.startswith(("peak", "LP_peak", "LP_dualerr", "forced"))
                    else "mean"
                )
                for k in t.columns
                if k != "seed"
            }
        )
        .to_dict()
    )
    for mode in ["causal", "preview"]:
        if q["breach_" + mode]:
            q["saving_" + mode] = np.nan
    print("LP and preview:", q, flush=True)
    return t, pd.DataFrame([q])


def main():
    credit = pd.read_csv(here.parent / "secure/credit.csv")
    grouped = []
    years = []
    diag = []
    ceilings = []
    for P in [4.0, 5.25]:
        cr = credit.query("P==@P").set_index("b")
        f = cr.loc[1992, "base"]
        assert cr.X0.eq(0).all() and cr.base.eq(f).all()
        train, g = run(P, f, 1992, seeds, rates)
        assert len(train) == 5 * 10 * 14
        assert abs(g.loc[g.S == 0, "cost"].item() - cr.at[1992, "fixed"]) < 0.01
        select = lambda df: df.sort_values(["cost", "S"]).iloc[0].S
        winner = select(g[g.breach == 0])
        strict = select(g[(g.breach == 0) & (g.zero_breach == 0)])
        print("P=", P, "target", f, "selected", winner, "strict", strict, flush=True)
        print(g.round(5).to_string(index=False), flush=True)
        offered = sorted(set([0.0, winner, strict]))
        test, u = run(P, f, 2002, seeds, offered)
        transfer, t = run(P, f, 2018, range(501, 506), offered)
        a = pd.concat([g, u, t], ignore_index=True)
        a["selected"] = a.S.eq(winner)
        a["strict_selected"] = a.S.eq(strict)
        for start in [2002, 2018]:
            actual = a[(a.S == 0) & (a.start == start)].cost.item()
            assert abs(cr.at[start, "fixed"] - actual) < 0.01
        pair = test[test.S.eq(winner)].sort_values(["year", "seed"])
        if not pair.breach.sum():
            lo, hi = conf(pair.saving)
            a.loc[(a.start == 2002) & a.selected, "lo"] = lo
            a.loc[(a.start == 2002) & a.selected, "hi"] = hi
        print(a[a.start > 1992].round(5).to_string(index=False), flush=True)
        grouped.append(a)
        years.extend([train, test, transfer])
        pd.concat(grouped).to_csv(here / "full_rates.csv", index=False)
        pd.concat(years).to_csv(here / "full_years.csv", index=False)
        tab, summary = benchmark(P, f, winner)
        if winner and not pair.breach.sum():
            assert abs(summary.saving_causal.item() - pair.saving.mean()) < 0.01
        diag.append(tab)
        ceilings.append(summary)
        pd.concat(diag).to_csv(here / "full_bounds.csv", index=False)
        pd.concat(ceilings).to_csv(here / "full_summary.csv", index=False)


if __name__ == "__main__":
    main()


def strict_checks():
    """Repeat the bound only when adding the isolated-zero screen changes the selected rate."""
    tests = pd.read_csv(here / "full_rates.csv")
    years = pd.read_csv(here / "full_years.csv")
    details = []
    variants = []
    for P in [4.0, 5.25]:
        rateset = tests[(tests.P == P) & (tests.start == 1992)]
        f = rateset.target.unique().item()
        winner = rateset[rateset.selected].S.item()
        strict = rateset[rateset.strict_selected].S.item()
        if winner == strict:
            continue
        pair = years.query("P==@P and S==@strict and start==2002").sort_values(["year", "seed"])
        tab, sm = benchmark(P, f, strict)
        if not pair.breach.sum():
            assert abs(sm.saving_causal.item() - pair.saving.mean()) < 0.01
            lo, hi = conf(pair.saving)
            sm["lo"] = lo
            sm["hi"] = hi
        variants.append(sm)
        for seed in seeds:
            z = profile(net, seed, 1992)
            d = calc(z, H, f, 0, 0, P, w, detail=True, user=1.0)[1]
            b, debt, cur, e, act, sq, spill = causal(z, H, winner / 1000, d).T
            opening = np.r_[0, b[:-1]]
            zero = np.maximum(0, h + d[:, 0] - d[:, 3] - cur - np.minimum(5.6, opening))
            for idx in np.flatnonzero(zero > P + eps):
                details.append(
                    dict(
                        P=P,
                        seed=seed,
                        year=1992 + idx // 8760,
                        hour0=idx % 8760,
                        S=winner,
                        stock=opening[idx],
                        cavern=d[idx, 0],
                        regular=d[idx, 3],
                        response=cur[idx],
                        production=z.pro[idx],
                        observed=e[idx],
                        zero=zero[idx],
                        excess_kg=1000 * (zero[idx] - P),
                    )
                )
        assert (
            len([v for v in details if v["P"] == P]) == rateset[rateset.selected].zero_breach.item()
        )
    if variants:
        pd.concat(variants).to_csv(here / "full_strict.csv", index=False)
    if details:
        pd.DataFrame(details).to_csv(here / "full_shocks.csv", index=False)


if __name__ == "__main__":
    strict_checks()
