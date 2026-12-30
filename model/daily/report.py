from daycost import np, pd, root, unit, h, quota


def planvalues():
    d = pd.read_csv(root / "accounts.csv")
    d = d[d.feasible]
    values = []
    for (t, n, v), g in d.groupby(["start", "net", "V"]):
        for order, part in [("surplus", g[g.active == 0]), ("both", g)]:
            if not len(part):
                continue
            for rate in (0, 0.5 * unit, unit, 2 * unit):
                x = part.assign(total=part.cost + rate * part.capacity).sort_values(
                    ["total", "active", "plan"]
                )
                fixed = x[x.plan.isin(["cap", "regular"])]
                if fixed.empty:
                    continue
                leader = fixed.iloc[0]
                for pl, r in x.groupby("plan"):
                    y = r.iloc[0]
                    values.append(
                        dict(
                            start=t,
                            net=n,
                            V=v,
                            menu=order,
                            rate=rate / unit,
                            plan=pl,
                            active=y.active,
                            K=y.capacity,
                            variable=y.cost,
                            cost=y.total,
                            reference=leader.plan,
                            ref_active=leader.active,
                            fixed=leader.total,
                            gain=leader.total - y.total,
                        )
                    )
    out = pd.DataFrame(values)
    out.to_csv(root / "comparison.csv", index=False)
    return out


def investment():
    keys = ["H", "target", "rule", "S", "X", "active"]
    z = pd.concat(
        [pd.read_csv(x) for x in sorted((root / "runs").glob("*.csv"))], ignore_index=True
    )
    assert len(z) == 3 * 7 * 5 * 14 * 7 * 2
    z["X"] = 0.0
    zz = pd.concat(
        [pd.read_csv(x) for x in sorted((root / "extended").glob("*.csv"))], ignore_index=True
    )
    z = pd.concat([z, zz], ignore_index=True)
    assert len(z) == 3 * 7 * 5 * 14 * 44 * 2
    assert not z.duplicated(["seed", "start"] + keys).any()
    a = (
        z.groupby(["start"] + keys)
        .agg(
            K=("K", "max"),
            operating=("operating", "mean"),
            draw=("draw", "mean"),
            port=("port", "max"),
            end=("end", "max"),
            times=("K", "size"),
        )
        .reset_index()
    )
    assert (a.times == 5).all()
    a["valid"] = (a.port <= 1e-7) & (a.end <= 1e-7)
    a.loc[~a.valid, "operating"] = np.nan
    a["volume"] = a.K + (a.H - 2) * h
    a["total"] = a.operating + unit * a.volume
    a.to_csv(root / "plans.csv", index=False)

    def pick(x, charge):
        x = x[x.valid].copy()
        if len(x) == 0:
            return None
        x["bill"] = x.operating + charge * x.volume
        return x.sort_values(["bill", "S", "X", "H", "target", "active", "rule"]).iloc[0]

    results = []
    for start, later in [(1992, 2002), (2002, 2018)]:
        prev = a[a.start == start]
        nxt = a[a.start == later].set_index(keys)
        for factor in [0.5, 1.0, 2.0]:
            charge = factor * unit
            for label, g in [("two", prev[prev.H == 2]), ("expanded", prev)]:
                for offer, sub in [("fixed", g[g.S == 0]), ("response", g[g.S > 0]), ("either", g)]:
                    r = pick(sub, charge)
                    if r is None:
                        continue
                    u = nxt.loc[tuple(r[k] for k in keys)]
                    ok = (u.K <= r.K + 1e-7) and u.valid
                    results.append(
                        dict(
                            start=start,
                            later=later,
                            factor=factor,
                            menu=label,
                            offer=offer,
                            **{k: r[k] for k in keys},
                            K=r.K,
                            op=r.operating,
                            selection=r.bill,
                            later_K=u.K,
                            feasible=ok,
                            later_cost=u.operating + charge * r.volume if ok else np.nan,
                        )
                    )
    y = pd.DataFrame(results)
    y.to_csv(root / "transfer.csv", index=False)
    print(y.query("factor==1").round(3).to_string(index=False))
    return a, y


if __name__ == "__main__":
    planvalues()
    investment()
