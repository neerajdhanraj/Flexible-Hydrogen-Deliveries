"""Check the numerical results in Sections 5.1–5.14 of the refinery study.

Run from the model directory. This reads existing arrays and tables. It does
not rerun optimisation or write to the simulation output directories.
"""

from pathlib import Path

import numpy as np
import pandas as pd


DEMAND = 30000 / 8760
GAP = DEMAND - 15 * 0.225
UNIT_COST = 33.33 * 9703 * (0.05 / (1 - 1.05**-25) + 0.03)
FIXED = ["cap", "regular"]
PLANS = FIXED + ["flex75", "flex100"]


def csv(name):
    return pd.read_csv(name + ".csv")


def require(test, description):
    if not test:
        raise ValueError(description)


def check(description, value, expected, places=0):
    """Accept at most half a unit in the last reported decimal place."""
    actual = np.asarray(value, dtype=float)
    target = np.asarray(expected, dtype=float)
    tol = 0.5 * 10.0 ** (-places) + 1e-8
    if actual.shape != target.shape or not np.allclose(actual, target, atol=tol, rtol=0):
        raise ValueError(f"{description}: expected {target}, got {actual}")


def row(df, **keys):
    for name, value in keys.items():
        df = df[df[name] == value]
    require(len(df) == 1, f"Expected a single record for {keys}, found {len(df)}")
    return df.iloc[0]


def physical():
    def load(name, years=38):
        a = np.load(Path("input") / (name + ".npy"), allow_pickle=False)
        require(a.shape == (8760 * years,) and np.isfinite(a).all(), name)
        return a

    def shift(q):
        return np.maximum(GAP - q, 0).sum() / 38

    check("Withdrawal shortfall (kg/h)", GAP * 1000, 49.66, 2)
    check("Storage charge (EUR/t/year)", UNIT_COST, 32648)
    check("Cost of one hour (EUR/year)", UNIT_COST * DEMAND, 111809)
    p = load("wind240_mw")
    q = load("wind240_base")
    check("Annual delivery adjustment", [shift(load("wind120_base")), shift(q)], [1.76, 8.28], 2)
    check("Output (kt/year)", q.sum() / 38000, 35.63, 2)
    base = row(csv("plant/diagnostics"), profile="wind240", variant="base")
    check("Specific energy (kWh/kg)", base.energy * 38 / q.sum(), 53.97, 2)
    check("Hours at zero and below withdrawal gap", [(q == 0).sum(), (q < GAP).sum()], [6335, 6341])
    check("Shift from stops and in total", [(q == 0).sum() * GAP / 38, shift(q)], [8.278, 8.280], 3)
    shifts = [shift(q)] + [shift(load(f"wind240_s{s}")) for s in (7, 23, 77, 99)]
    check("Five outage histories", [min(shifts), max(shifts)], [8.23, 8.29], 2)
    check(
        "No outages: modular and single-unit",
        [
            shift(load("wind240_no_outage")),
            shift(np.where(p < 15, 0, p * 5.6 / 300)),
            shift(np.where(p < 30, 0, p * 5.6 / 300)),
        ],
        [8.23, 9.70, 15.35],
        2,
    )
    limits = np.flatnonzero(np.diff(np.r_[False, p < 30, False])).reshape(-1, 2)
    start, end = max(limits, key=lambda pair: pair[1] - pair[0])
    check("Longest spell and producing hours", [end - start, (q[start:end] > 0).sum()], [30, 8])
    check("Production within the spell", q[start:end].sum(), 2.62, 2)

    mw = {n: load(f"site{n}_mw_2010_2017", 8) for n in (120, 240, 635)}
    check("Mean Lingen power (MW)", [mw[240].mean(), mw[635].mean()], [231.68, 231.77], 2)
    ref = mw[635] < 0.1
    check("Hours below 0.1 MW at 635 sites", ref.sum(), 989)
    for n, counts in [(240, [836, 153, 510]), (120, [241, 748, 0])]:
        low = mw[n] < 0.1
        check(
            f"{n} nodes: common, missed, added",
            [(ref & low).sum(), (ref & ~low).sum(), (~ref & low).sum()],
            counts,
        )

    errors = csv("better/forecast/metrics").query("first == 2002 and last == 2016")
    groups = errors.groupby(["net", "lead", "model"])
    require(groups.seed.nunique().eq(5).all(), "Forecast histories")
    mae = groups.mae.mean().unstack()
    require(len(mae) == 10 and (mae.status < mae.prior).all(), "MAE over all five leads")
    check(
        "Cavern order MAE",
        mae.loc[[(240, 2), (120, 2)], ["prior", "status"]],
        [[0.427, 0.368], [0.399, 0.337]],
        3,
    )


def screening():
    a = csv("resample/margins").rename(columns={"cap": "P"})
    full = csv("fullcredit/final").astype({"w": float})
    keys = ["P", "net", "H", "w"]
    matched = a.merge(full.loc[full.w == 15, keys + ["optcost"]], on=keys, validate="m:1")
    passed = ["fixed", "gain", "loss"]
    expected = {
        0.0: [135, 0, 49, 146, 29],
        0.1: [140, 5, 39, 146, 29],
        0.2: [145, 0, 34, 151, 30],
        0.4: [155, 0, 33, 142, 28],
        0.6: [170, 5, 20, 135, 26],
    }
    for margin, counts in expected.items():
        z = a[a.margin == margin]
        m = matched[matched.margin == margin]
        require(
            len(z) == 330 and len(m) == 42 and not z.duplicated(keys).any(),
            f"Number of screens at {margin}",
        )
        statuses = z.status
        check(
            f"Table 4, margin {margin}",
            [
                (statuses == "empty").sum(),
                (statuses == "onlyflex").sum(),
                (statuses == "breach").sum(),
                statuses.isin(passed).sum(),
                m.status.isin(passed).sum(),
            ],
            counts,
        )
    original = a[a.margin == 0]
    check("No margin: fixed, saving, loss", original.status.value_counts()[passed], [54, 89, 3])
    subset = original.query("net == 240 and H == 2 and w == 15")
    lo, hi = row(subset, P=5), row(subset, P=5.25)
    check("5 t/h", [lo.nplan, lo.S, lo.theta, lo.gain], [19, 75, 1, 17263])
    check(
        "t/h",
        [hi.nplan, hi.S, hi.theta, hi.peak_test, hi.base_peak],
        [38, 100, 0.975, 5.318, 5.332],
        3,
    )
    draws = row(csv("resample/uncertainty"), H=2, net=240, cap=5.25, w=15)
    check("Reselection breaches", [draws.breach, draws.draws], [5919, 10000])
    paired = original.merge(a[a.margin == 0.2], on=keys, validate="1:1")
    cost_change = paired.selected_bill_y - paired.selected_bill_x
    check("0.2 t/h margin", [cost_change.count(), cost_change.mean()], [146, 16268])
    check(
        "Breaches now without a plan",
        ((paired.status_x == "breach") & (paired.status_y == "empty")).sum(),
        10,
    )
    peak = csv("firm/peak").query("H == 2 and net == 240 and year == 2006 and hour == 800")
    for kind, value in [("fixed", 5.344), ("best", 5.330)]:
        g = peak[peak.kind == kind]
        require(len(g) == g.seed.nunique() == 4, "Number of February 2006 peaks")
        check(
            kind + " peak",
            g[["forecast", "injection", "regular", "production", "residual"]],
            [[5.297, 1.919, 0, 0, value]] * 4,
            3,
        )
    check(
        "Maximum response from normal output (kg)",
        peak.loc[peak.kind == "best", "response"] * 1000,
        [14.06] * 4,
        2,
    )
    same = matched[matched.margin == 0]
    check("Original rule, matched cases", same.status.value_counts()[["empty", "breach"]], [7, 6])
    z = same[same.status.isin(passed)]
    difference = z.optcost - z.selected_bill
    check("Full credit minus screening", [difference.median(), difference.mean()], [8, 164877])
    check("Largest cost increase (million EUR/year)", difference.max() / 1e6, 3.76, 2)


def guarded():
    full = csv("fullcredit/final")
    limited = csv("secure/final")
    replay = csv("secure/transfer").query("rule == 'guard' and w == 15")
    for df in (full, limited):
        z = df[df.w == 15]
        require(len(z) == 42 and z.eligible.eq(266).all(), "Guarded selection")
        require(
            (z[["basepeak", "optpeak"]].max(axis=1) <= z.P + 1e-7).all(), "Guarded delivery peak"
        )
        check("Saving from paired costs", z.basecost - z.optcost, z.gain, 5)
    z = full[full.w == 15]
    require(len(replay) == 42 and replay.both.all(), "Limited-credit replay")
    require(
        (z[["transferfixed", "transferpeak"]].max(axis=1) <= z.P + 1e-7).all(), "Full-credit replay"
    )
    for col, counts in [("gain", [27, 6, 9]), ("transfer", [24, 9, 9])]:
        check(col, [(z[col] > 1e-5).sum(), (z[col] < -1e-5).sum(), (z.planS == 0).sum()], counts)
    for df, values in [(full, [75, 54.93, 54.32]), (limited, [25, 519.51, 543.18])]:
        r = row(df, net=240, P=4, H=2, w=15)
        check(
            "Target (%), regular and emergency gas",
            [100 * r.plantheta, r.basereg, r.baseem],
            values,
            2,
        )

    # P, H, emergency price, S, saving, reselection limits, regional replay.
    table = [
        (4, 2, 15, 0, 0, -302193, 156945, 0),
        (5.25, 2, 15, 75, 16624, 8751, 49182, 15922),
        (5.25, 3, 15, 75, 5388, 1037, 95413, 6822),
        (5.25, 4, 15, 7.5, -45, -887, 176, -41),
        (5.6, 2, 15, 75, 19412, 10450, 63822, 20960),
        (5.25, 2, 5, 0, 0, -683, 246, 0),
        (5.25, 2, 20, 100, 76980, 12798, 92743, 77936),
        (5.6, 2, 5, 0, 0, 0, 0, 0),
        (5.6, 2, 20, 100, 80931, 12963, 113519, 84579),
    ]
    for p, h, w, s, *outcome in table:
        r = row(full, net=240, P=p, H=h, w=w)
        check("Table 5, response", r.planS, s, 2)
        check(f"Table 5, {p}, {h}, {w}", r[["gain", "blo", "bhi", "transfer"]], outcome)
    r = row(full, net=240, P=5.25, H=2, w=15)
    check(
        "t/h gas flows",
        r[["baseem", "optem", "basereg", "optreg"]],
        [45.55, 43.46, 42.30, 43.03],
        2,
    )
    check("t/h peak", [r.basepeak, r.optpeak], [5.250, 5.161], 3)
    check("t/h fees", [r.fitgain, 100 + r.fitgain / r.planS, r.fee], [11758, 257, 427])
    check("Highest fee: rate", r.marginal, 2.5, 2)
    check(
        "Fixed choices, neutral stock valuation and draw counts",
        r[["lo", "hi", "lowNeutral", "highNeutral", "freq", "loss"]],
        [12234, 20992, 9105, 48706, 8088, 38],
    )
    check(
        "Reselection with four hours",
        row(full, net=240, P=5.25, H=4, w=15)[["freq", "loss"]],
        [618, 5183],
    )
    check("No response in 4 t/h draws", row(full, net=240, P=4, H=2, w=15).fixed, 1795)
    r = row(limited, net=240, P=5.25, H=2, w=15)
    check("Limited-credit saving", [r.gain, r.blo, r.bhi], [27218, -299226, 130595])
    check("Limited-credit replay", row(replay, net=240, P=5.25, H=2).gain, -255675)
    r = row(full, net=240, P=5.25, H=2, w=20)
    check("EUR 20/kg: response and retargeting", [r.common, r.gain - r.common], [25825, 51156])


def prices():
    offers = csv("tariff/selection")
    env = row(csv("tariff/envelope"), case=0, S=75)
    check("75 kg/h fee interval", [env.low, env.high], [72, 133])
    scenarios = offers.query("fee == 100 and setup == 0").set_index("case")
    check("Delay cases", scenarios.loc[[1, 0, 2, 3], "delay"], [0, 15, 30, 45])
    check("Response versus delay", scenarios.loc[[1, 0, 2, 3], "S"], [100, 75, 75, 49.66], 2)
    check(
        "Delay and ramp sensitivities",
        scenarios.loc[[1, 3, 4, 5, 6, 7], "gain"],
        [21752, 8981, 9116, 26783, 16821, 14918],
    )
    check(
        "Response at EUR 70 and 150",
        [row(offers, case=0, fee=fee, setup=0).S for fee in [70, 150]],
        [100, 49.66],
        2,
    )
    change = csv("tariff/contrast").query("case == 0").set_index("S").selection
    check("Difference in selection at 75 and 100 kg/h", change[75] - change[100], 695)

    alt = csv("tariff/alternatives")
    for start, net, s, gain in [
        (1992, 240, 75, -37908),
        (2002, 240, 75, -11699),
        (2018, 240, 75, 150117),
        (2018, 240, 0, 134195),
        (2010, 240, 0, -12729),
        (2010, 240, 75, 6736),
        (2010, 635, 0, -47982),
        (2010, 635, 75, -29581),
    ]:
        a = row(alt, start=start, net=net, rule="full", S=s)
        b = row(alt, start=start, net=net, rule="static", S=0)
        check(f"Injection cap comparator, {start}, {net}, {s}", b["mean"] - a["mean"], gain)
        if start == 2002:
            check(
                "Cap minus 75 kg/h: emergency and injection",
                [b.em - a.em, b.inj - a.inj],
                [3.89, -56.14],
                2,
            )
            check("Regular purchases, full and capped", [a.reg, b.reg], [43.03, 34.63], 2)
            check("Regular purchases, difference before rounding", a.reg - b.reg, 8.405064, 6)
    z = csv("supplyrisk/summary").query("H == 2 and P == 4").set_index("rule")
    check(
        "Cap cost at 4 t/h (million EUR/year)",
        (z.loc["simple", "bill"] - z.loc["fixed", "bill"]) / 1e6,
        7.66,
        2,
    )


def spatial():
    z = csv("spatial/annual").query("case == 'selected' and start == 2010")
    keys = ["net", "H", "P"]
    require(not z.duplicated(keys + ["year", "seed"]).any(), "Duplicated network schedule")
    require((z[["fixed_peak", "peak"]].max(axis=1) <= z.P + 1e-7).all(), "Spatial peak")
    groups = z.groupby(keys)
    require(len(groups) == 45 and groups.size().eq(40).all(), "Matched network comparisons")
    check("Annual savings", z.fixed_cost - z.cost, z.gain, 5)
    a = z[z.P == 5.25]
    gains = a.pivot_table(values="gain", index="net", columns="H", aggfunc="mean")
    check(
        "Network savings at 5.25 t/h",
        gains.loc[[120, 240, 635], [2, 3, 4]],
        [[13017, 2124, -308], [19465, 8022, 550], [18401, 5749, 342]],
    )
    wins = (a.gain > 0).groupby([a.net, a.H]).sum()
    check("Positive years", wins.loc[[(120, 2), (240, 2), (635, 2), (635, 4)]], [39, 40, 40, 15])
    sites = a.query("net == 635 and H == 2")
    check("635-site peak demand", [sites.fixed_peak.max(), sites.peak.max()], [5.25, 5.161], 3)

    b = csv("spatial/comparison").query("case == 'short' and start == 2014")
    require((b.S == 75).all(), "Short selection rate")
    check(
        "Locally selected schedules",
        [row(b, net=n, origin=n).gain for n in (240, 635)],
        [16248, 24049],
    )
    for n, vals in [(120, [-44286, 8375]), (635, [-63588, 8418])]:
        r = row(b, origin=120, net=n)
        check("120-node policy transfer", [r.change_target, r.same_target], vals)
    check("120-node policy applied to 635 sites", row(b, origin=120, net=635).gain, -55170)


def fixed_orders():
    limited = csv("boundnew/summary")
    full = pd.concat([csv("boundnew/full_summary"), csv("boundnew/full_strict")]).assign(H=2)
    joint = {"limited": csv("secure/final"), "full": csv("fullcredit/final")}
    # Credit, P, H, response under fixed orders, joint, forecast, preview, LP.
    table = [
        ("limited", 4, 2, 100, 0, 232926, 335627, 693033),
        ("limited", 4, 4, 37.5, 261, -607, 2964, 18451),
        ("limited", 5.25, 2, 100, 27218, 25001, 73743, 168327),
        ("limited", 5.25, 4, 20, 264, 69, 2296, 16722),
        ("full", 4, 2, 100, 0, 27298, 77838, 183606),
        ("full", 4, 2, 75, 0, 25465, 67059, 156008),
        ("full", 5.25, 2, 100, 16624, 23554, 74017, 175081),
    ]
    for rule, p, h, s, *savings in table:
        r = row(full if rule == "full" else limited, P=p, H=h, S=s)
        j = row(joint[rule], P=p, H=h, w=15, net=240)
        check(
            f"Table 6, {rule}, {p}, {h}, {s}",
            [j.gain, r.saving_causal, r.saving_preview, r.ceiling],
            savings,
        )
        require(r.ceiling + 1e-5 >= max(r.saving_causal, r.saving_preview), "LP bound")
    rates = csv("boundnew/selection_rates")
    check("Limited-credit replay", row(rates, S=100, start=2018).saving, 148283)
    check("Emergency gas with unchanged orders", row(rates, S=100, start=2002).emergency, 524.66, 2)
    shocks = csv("boundnew/full_shocks")
    require(len(shocks) == 4 and (shocks.year == 1997).all(), "Isolated production loss")
    check(
        "Loss of production (t)",
        shocks[["stock", "cavern", "regular", "response", "production", "observed", "zero"]],
        [[0.44126, 1.57534, 0.54200, 0.01406, 2.98941, 1.01327, 4.00267]] * 4,
        5,
    )
    annual = csv("boundnew/full_years")
    for p, s, replay in [(4, 75, 38185), (5.25, 100, 23088)]:
        a = annual[(annual.P == p) & (annual.S == s) & (annual.start > 1992)]
        require(
            len(a) == 85 and (a.saving > 0).all() and (a.zero_breach == 0).all(),
            "Strict test of full-credit orders",
        )
        check("Fixed-order replay", a[a.start == 2018].saving.mean(), replay)


def emergency():
    z = csv("supplyrisk/summary").query("P == 5.25 and H == 2").set_index("rule")
    check(
        "Reduction to 4.5 t/h",
        z.loc["guard", ["derate_hrs", "derate_mass", "derate_refinery_lb"]],
        [50, 9.665, 0],
        3,
    )
    check(
        "Cost of preparing for derating",
        [z.bill["adapt"] - z.bill["guard"], z.bill["adapt_fixed"] - z.bill["adapt"]],
        [30468, 29751],
    )
    quota = csv("supplyrisk/quota").query("P == 5.25 and H == 2 and start == 2002")
    check(
        "UTC day, moving 24 hours, failed days and year-history pairs",
        quota.set_index("rule").loc[
            ["fixed", "guard"], ["peakday", "peak24", "day_count", "year_count"]
        ],
        [[25.63, 36.59, 26, 15], [25.03, 35.61, 26, 15]],
        2,
    )
    stocks = csv("supplyrisk/opening").query("S == 75 and (years == 14 or stock >= 48)")
    check("Later start or larger opening stock", stocks[["days", "daymax"]], [[24, 18.12]] * 5, 2)
    curve = csv("tariff/quota_curve").query("start == 2010 and net == 635 and S == 75 and Q <= 7.5")
    require(not curve.empty and not curve.available.any(), "Connection limit at 635 sites")


def reserve_cost():
    # Derive Table 7 independently of the reported comparison summaries.
    allowance = row(csv("supplyrisk/quota"), P=5.25, H=2, start=2002, rule="fixed").Q
    check("Daily allowance", allowance, 10.40, 2)
    accounts = csv("daily/accounts")
    a = accounts[np.isclose(accounts.V, allowance, rtol=0, atol=1e-8)].copy()
    a["investment"] = a.cost + a.capacity * UNIT_COST

    def values(year, net):
        z = a[(a.start == year) & (a.net == net)]
        require(len(z) == 8 and z.feasible.all(), "Four schedules and two refill rules")
        k = z.pivot(index="plan", columns="active", values="capacity").loc[PLANS, [0, 1]]
        bills = pd.DataFrame(
            {
                "existing": z.groupby("plan").cost.min(),
                "surplus": z.loc[z.active == 0].set_index("plan").investment,
                "either": z.groupby("plan").investment.min(),
            }
        ).loc[PLANS]
        return k, bills.loc[FIXED].min() - bills

    k, gains = values(2002, 240)
    check(
        "Table 7, reserves", k, [[28.30, 22.30], [19.26, 13.26], [18.00, 12.00], [31.43, 25.43]], 2
    )
    check(
        "Table 7, annual savings",
        gains,
        [[0, -262912, -263414], [-32332, 0, 0], [-16668, 56832, 57095], [28499, -336653, -337522]],
    )
    check("Comparison with cap alone", gains.surplus.flex75 - gains.surplus.cap, 319744)
    k, gains = values(2010, 635)
    check("635-site reserves", k.loc[["cap", "flex75"]], [[44.37, 32.76], [37.43, 32.13]], 2)
    check("635-site savings", gains.loc["flex75", ["surplus", "either"]], [35139, -8814])
    k, _ = values(2010, 240)
    check("240-node reserve", k.loc["flex75", 0], 45.01, 2)
    intervals = csv("daily/intervals")
    for year, net, bounds in [(2002, 240, [21.99, 24.57]), (2010, 635, [43.55, 65.82])]:
        x = intervals[(intervals.start == year) & (intervals.net == net)]
        fixed = x[x.winner.isin(FIXED)]
        check("Range favouring fixed delivery", [fixed.left.min(), fixed.right.max()], bounds, 2)


def investment():
    plans = csv("daily/plans")
    check(
        "Table 3, buffer targets",
        np.sort(plans.target.unique()) * 100,
        [25, 37.5, 50, 56.25, 62.5, 68.75, 75, 78.75, 82.5, 87.5, 92.5, 95, 97.5, 100],
        2,
    )
    check(
        "Table 3, response rates",
        np.sort(plans.S.unique()),
        [0, 2.5, 5, 7.5, 10, 12.5, 15, 20, 25, 30, 37.5, 49.66, 75, 100],
        2,
    )
    check("Table 3, withdrawal", np.sort(plans.X.unique()), [0, 2.5, 5, 12.5, 25, 49.66], 2)
    keys = ["H", "target", "rule", "S", "X", "active"]
    require(not plans.duplicated(keys + ["start"]).any(), "Duplicate investment design")
    require((plans.times == 5).all() and set(plans.H) == set(range(2, 9)), "Investment grid")
    counts = plans.groupby("start").size().to_dict()
    require(counts == {1992: 8624, 2002: 8624, 2018: 8624}, "Distinct designs per period")
    transfer = csv("daily/transfer")
    # Reselect within each menu, then apply the same plan and installed
    # capacity in the following period. A failed schedule has no saving.
    for t in transfer.itertuples():
        eligible = plans[(plans.start == t.start) & plans.valid]
        if t.menu == "two":
            eligible = eligible[eligible.H == 2]
        if t.offer == "fixed":
            eligible = eligible[eligible.S == 0]
        elif t.offer == "response":
            eligible = eligible[eligible.S > 0]
        unit = UNIT_COST * t.factor
        bills = eligible.operating + unit * (eligible.K + (eligible.H - 2) * DEMAND)
        chosen = {k: getattr(t, k) for k in keys}
        selected = row(eligible, **chosen)
        bill = selected.operating + unit * (selected.K + (selected.H - 2) * DEMAND)
        check("Least feasible cost", [bill, t.selection], [bills.min()] * 2, 4)
        later = row(plans, start=t.later, **chosen)
        feasible = later.valid and later.K <= selected.K + 1e-7
        require(feasible == t.feasible and feasible == pd.notna(t.later_cost), "Transfer status")
        if feasible:
            check(
                "Later cost using installed volume",
                t.later_cost,
                later.operating + unit * (selected.K + (selected.H - 2) * DEMAND),
                4,
            )
    early = transfer.query("start == 1992 and factor == 1")
    require(not early.feasible.any(), "Early choices should fail later")
    chosen = transfer[transfer.start == 2002]
    two = row(chosen, menu="two", factor=1, offer="response")
    check("Two hours: response and reserve", [two.S, two.K], [75, 8.35], 2)
    expanded = chosen[chosen.menu == "expanded"]
    for factor, hours, saving in [(0.5, 7, 6325), (1, 6, 28785), (2, 5, 67785)]:
        f = row(expanded, factor=factor, offer="fixed")
        r = row(expanded, factor=factor, offer="response")
        check(
            "Later saving and buffer hours",
            [f.later_cost - r.later_cost, f.H, r.H, r.S],
            [saving, hours, hours, 100],
        )
    f = row(expanded, factor=1, offer="fixed")
    r = row(expanded, factor=1, offer="response")
    check("Six-hour reserves", [f.K, r.K], [1.50, 0.66], 2)
    capital = (f.K - r.K) * UNIT_COST
    check(
        "Six-hour cost decomposition",
        [capital, r.op - f.op, f.selection - r.selection, f.later_cost - r.later_cost - capital],
        [27207, 357, 26850, 1579],
    )

    stock = csv("daily/initial")
    old = stock[stock.seed < 1000]
    original = old[old.stock == 24]
    require(
        len(original) == 10 and set(original[original.need > 1e-7].seed) == {23},
        "History determining reserve",
    )
    # The paid column includes installed reserve. Resize both plans for
    # the original five histories before taking their difference at 48 h.
    more = old[old.stock == 48]
    require(more.ok.all() and more.need.max() <= 1e-7, "Reserve after doubling stock")
    resized = (more.paid - UNIT_COST * more.installed).groupby(more.S).mean()
    check("48 h saving after resizing", resized[0] - resized[100], -351)
    new = stock[stock.seed >= 1001]
    check(
        "Passed outage histories for fixed and flexible delivery",
        new.groupby(["stock", "S"]).ok.sum().unstack().loc[[24, 48, 72, 168], [0, 100]],
        [[43, 43], [49, 48], [50, 50], [50, 50]],
    )
    failed = new[(new.stock == 24) & ~new.ok]
    require(
        set(failed.day_of_year) == {9, 10} and (failed.peak_year == 2002).all(),
        "Peak dates in failed histories",
    )
    for start, passing, saving in [(2002, 43, 27130), (2018, 50, 29234)]:
        z = csv(f"daily/outages{start}").query("seed >= 1001")
        require(set(z.seed) == set(range(1001, 1051)) and len(z) == 100, "Fresh histories")
        require((z.ok == z.paid.notna()).all(), "Invalid histories must have no price")
        bills = z.pivot(index="seed", columns="S", values="paid").dropna()
        check(
            "Paired replay, count and mean saving",
            [len(bills), (bills[0] - bills[100]).mean()],
            [passing, saving],
        )


def carryover():
    z = csv("expiry/summary").query(
        "selection == 'initial' and P == 5.25 and H == 2 and start == 2002"
    )
    for name, emergency, cost, gain in [
        ("continuous", 43.46, 0, 16624),
        ("restore", 64.35, 1045175, 21480),
        ("empty", 79.45, 1308726, 23093),
    ]:
        r = row(z, policy=name)
        check(f"Table 8, emergency purchases: {name}", r.emergency, emergency, 2)
        check(
            f"Table 8, costs: {name}",
            [r.cost - row(z, policy="continuous").cost, r.fixed_cost - r.cost],
            [cost, gain],
        )
    lapse = z[z.policy == "lapse"]
    require(set(lapse.missed) == set(range(2003, 2016)), "Single-year lapses")
    excess = (lapse.cost - row(z, policy="restore").cost) * 15 / 1e6
    check(
        "Lapse costs, million EUR",
        [excess.min(), excess.median(), excess.max()],
        [24.72, 26.19, 31.78],
        2,
    )


if __name__ == "__main__":
    for label, test in [
        ("Production, network resolution and forecasts", physical),
        ("Screening margins", screening),
        ("Guarded orders and uncertainty", guarded),
        ("Fees, ramps and alternative purchases", prices),
        ("Network comparisons and policy transfer", spatial),
        ("Fixed orders and information", fixed_orders),
        ("Hourly and daily supply limits", emergency),
        ("Reserve and refill costs", reserve_cost),
        ("Advance choices, opening stock and outages", investment),
        ("Booking renewal", carryover),
    ]:
        test()
        print("OK", label)
