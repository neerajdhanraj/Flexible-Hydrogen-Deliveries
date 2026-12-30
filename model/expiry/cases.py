"""Keep contract, target, trains, forecast and emergency capacity unchanged across rules."""

from annual import *

modes = {0: "continuous", 1: "restore", 2: "lapse", 3: "empty", 4: "no_flow"}


def evaluate(z, H, f, S, X, P, mode, loss):
    r, d = replay(z, H, f, S, X, P, mode, loss, detail=True)
    if mode == 0:
        q, e = calc(z, H, f, S, X, P, 15, True, user=1.0)
        np.testing.assert_array_equal(r, q)
        np.testing.assert_array_equal(d, e)
    n, y, b, regular, sale, dev, debt, sq, em = d.T[:9]
    stock = 24 * h + np.cumsum(n)
    marks = np.arange(1, len(z.years)) * Y + FIVE - 1
    covered = slice(None) if loss < 0 else slice(loss * Y + FIVE, (loss + 1) * Y + FIVE)
    a = annual(r, S, X, 15)
    return dict(
        cost=a.mean(),
        best=a.min(),
        worst=a.max(),
        regular=regular.sum() / len(a),
        sales=sale.sum() / len(a),
        emergency=em.sum() / len(a),
        peak=em.max(),
        breach=int((em > P + 1e-7).sum()),
        hoursofem=int((em > 1e-7).sum()),
        maxanniv=stock[marks].max(),
        minanniv=stock[marks].min(),
        inj=np.maximum(n, 0).sum() / len(a),
        gapem=em[covered].sum() if loss > 0 else np.nan,
        gapreg=regular[covered].sum() if loss > 0 else np.nan,
        gapinj=np.abs(n[covered]).sum() if loss > 0 else np.nan,
        gapb0=b[loss * Y + FIVE - 1] if loss > 0 else np.nan,
        gapb1=b[(loss + 1) * Y + FIVE - 1] if loss > 0 else np.nan,
    ), a


def runrow(row, seed, start, label):
    z = profile(240, seed, start)
    entries = []
    yearly = []
    assert not row.fixedX and not row.planX
    links = [(0, -1), (1, -1), (3, -1)]
    if start == 2002 and label == "initial":
        # Each omission covers a complete interior gas year; restore before end of study.
        links.extend((2, j) for j in range(1, len(z.years) - 1))
        if row.P == 5.25 and row.H == 2:
            links.extend((4, j) for j in range(1, len(z.years) - 1))
    for mode, loss in links:
        meta = dict(
            selection=label,
            P=row.P,
            H=row.H,
            start=start,
            seed=seed,
            policy=modes[mode],
            missed=loss + start if loss >= 0 else -1,
        )
        pars = (row.fixedtheta, 0.0, 0.0)
        x, ax = evaluate(z, row.H, *pars, row.P, mode, loss)
        if row.planS == 0:
            assert row.plantheta == row.fixedtheta
            j, aj = x, ax
        else:
            j, aj = evaluate(z, row.H, row.plantheta, row.planS, 0, row.P, mode, loss)
        entries.append(
            dict(
                **meta,
                theta0=row.fixedtheta,
                theta=row.plantheta,
                S=row.planS,
                **{"fixed_" + k: v for k, v in x.items()},
                **j,
                saving=x["cost"] - j["cost"],
            )
        )
        if mode in (0, 1, 3):
            for year, af, ap in zip(z.years, ax, aj):
                yearly.append(
                    dict(**meta, year=year, S=row.planS, fixed_cost=af, cost=ap, saving=af - ap)
                )
    return entries, yearly


def summary(d):
    means = [
        "fixed_cost",
        "cost",
        "saving",
        "emergency",
        "regular",
        "fixed_emergency",
        "fixed_regular",
        "sales",
        "inj",
        "gapem",
        "gapreg",
        "gapinj",
        "gapb0",
        "gapb1",
    ]
    u = d.groupby(["selection", "P", "H", "start", "policy", "missed"], as_index=False).agg(
        {
            **{key: "mean" for key in means},
            "peak": "max",
            "fixed_peak": "max",
            "breach": "sum",
            "fixed_breach": "sum",
            "minanniv": "min",
            "maxanniv": "max",
            "theta": "mean",
            "theta0": "mean",
            "S": "mean",
            "seed": "size",
        }
    )
    assert (u.seed == 5).all()
    out = []
    for _, z in u.groupby(["selection", "P", "H", "start"]):
        z = z.copy()
        first = z[z.policy == "continuous"].iloc[0]
        rest = z[z.policy == "restore"].iloc[0]
        z["cost_vs_continuous"] = z.cost - first.cost
        z["cost_vs_restore"] = z.cost - rest.cost
        z["saving_vs_restore"] = z.saving - rest.saving
        z["total_vs_restore"] = z.cost_vs_restore * (15 if first.start == 2002 else 2)
        out.append(z)
    return pd.concat(out)


if __name__ == "__main__":
    source = pd.read_csv(here.parent / "fullcredit/final.csv")
    source = source.query("net==240 and w==15 and H in [2,4] and P in [4,5.25]")
    entries = []
    years = []
    for r in source.itertuples():
        print("Working on", r.P, r.H, flush=True)
        for start, ss in [(2002, sorted(seeds)), (2018, range(501, 506))]:
            for seed in ss:
                a, b = runrow(r, seed, start, "initial")
                entries.extend(a)
                years.extend(b)
        u = summary(pd.DataFrame(entries))
        u.to_csv(here / "summary.csv", index=False)
        v = u[(u.P == r.P) & (u.H == r.H) & (u.policy == "continuous")]
        assert abs(v[v.start == 2002].saving.item() - r.gain) < 1e-5
        assert abs(v[v.start == 2018].saving.item() - r.transfer) < 1e-5
    pd.DataFrame(entries).to_csv(here / "histories.csv", index=False)
    pd.DataFrame(years).to_csv(here / "years.csv", index=False)
    print(
        u[u.missed == -1][
            [
                "P",
                "H",
                "start",
                "policy",
                "S",
                "saving",
                "cost_vs_continuous",
                "emergency",
                "peak",
                "minanniv",
                "maxanniv",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
