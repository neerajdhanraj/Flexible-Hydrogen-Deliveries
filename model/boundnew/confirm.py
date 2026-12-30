"""Selection and transfer of a refinery-only offer under fixed guarded orders."""

from matched import *
from dispatch import rates

P, H, net, f, w, eps = 4.0, 2, 240, 0.25, 15.0, 1e-7
assert len(rates) == 14 and rates[0] == 0 and max(rates) == 100


def byyear(v):
    return np.asarray(v).reshape(-1, 8760)


def replay(seed, year, menu):
    z = profile(net, seed, year)
    assert np.array_equal(z.years, np.arange(year, {1992: 2002, 2002: 2017, 2018: 2020}[year]))
    m, d = calc(z, H, f, 0, 0, P, w, detail=True)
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


def run(yr, ids, menu):
    a = pd.concat([replay(seed, yr, menu) for seed in ids], ignore_index=True)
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
    print(b.round(5).to_string(index=False), flush=True)
    return a, b


if __name__ == "__main__":
    # Validate settings only with the guarded, fixed-delivery training panel.
    c = choose((P, H, net, w))
    assert c["fixedtheta"] == f and c["fixedX"] == 0
    train, g = run(1992, seeds, rates)
    assert len(train) == 5 * 10 * 14
    assert abs(g.loc[g.S == 0, "cost"].item() - c["fixedfit"]) < 0.01
    select = lambda df: df.sort_values(["cost", "S"]).iloc[0].S
    winner = select(g[g.breach == 0])
    strict = select(g[(g.breach == 0) & (g.zero_breach == 0)])
    print(
        "Selected by observed feasibility:",
        winner,
        "and with additional zero check:",
        strict,
        flush=True,
    )
    offered = sorted(set([0.0, winner, strict]))
    test, u = run(2002, seeds, offered)
    transfer, t = run(2018, range(501, 506), offered)
    result = pd.concat([g, u, t], ignore_index=True)
    result["selected"] = result.S.eq(winner)
    result["strict_selected"] = result.S.eq(strict)
    result.to_csv(here / "selection_rates.csv", index=False)
    pd.concat([train, test, transfer], ignore_index=True).to_csv(
        here / "selection_years.csv", index=False
    )
