from price_sweep import *
import pandas as pd
import selectoffers as so

keys = ["w", "net", "H", "target", "S", "X"]


def data():
    a = so.load()
    a = a[a.H <= 4][d.cols].assign(w=15.0)
    x = a[a.S.eq(0)].copy()
    z = [a]
    for w in prices:
        if w != 15:
            z.append(x.assign(w=w))
    for file in sorted((p / "raw").glob("*.npz")):
        f = np.load(file)
        z.append(pd.DataFrame(f["data"], columns=f["cols"]))
    full = pd.concat(z, ignore_index=True)
    full["S"] = full.S.round(8)
    full["X"] = full.X.round(8)
    full["cost"] = (
        1000
        * (
            5 * full.backup
            + full.w * full.supplement
            - full.spill
            + 0.4 * full.injected
            + 0.5 * full.act
        )
        + 500 * full.square
        + 100 * full.S
        + 530.629 * full.X
    )
    assert not full.duplicated(keys + ["seed", "year"]).any()
    return full


def assemble(full, partial=False):
    out = []
    for (w, n, H), a in full.groupby(["w", "net", "H"]):
        if len(a) != 266 * 125:
            if partial:
                continue
            raise ValueError((w, n, H, len(a)))
        assert a.groupby(keys).size().eq(125).all()
        a = a.sort_values(["year", "seed", "S", "X", "target"])

        def study(df):
            t = (
                df.groupby(keys)
                .agg(
                    cost=("cost", "mean"),
                    supp=("supplement", "mean"),
                    peak=("peak_residual", "max"),
                    active=("short_hours", "mean"),
                )
                .reset_index()
            )
            return t.sort_values(["S", "X", "target"]).reset_index(drop=True)

        f, t = study(a[a.year < 2002]), study(a[a.year >= 2002])
        assert f[keys].equals(t[keys])
        obs = (
            a[a.year >= 2002]
            .pivot(index=["year", "seed"], columns=["S", "X", "target"], values="cost")
            .values
        )
        assert obs.shape == (75, 266)
        np.testing.assert_allclose(obs.mean(0), t.cost)
        for cap in [0, 1, 1.44, 2, 3, 3.375, 4, 4.5, 5, 5.25, 5.6]:
            g = f[f.peak <= cap + 1e-7]
            fixed = g[g.S.eq(0)]
            flex = g[g.S.gt(0)]
            row = dict(
                w=w,
                net=n,
                H=H,
                cap=cap,
                nplan=len(g),
                least_fit=f.peak.min(),
                least_test=t.peak.min(),
                status="empty",
            )
            if not len(g):
                out.append(row)
                continue
            j = g.cost.idxmin()
            row.update(
                S=f.S[j],
                X=f.X[j],
                theta=f.target[j],
                peak_fit=f.peak[j],
                peak_test=t.peak[j],
                mass=t.supp[j],
                freq=t.active[j],
                ok=t.peak[j] <= cap + 1e-7,
            )
            if not len(fixed):
                row.update(status="onlyflex")
                out.append(row)
                continue
            i = fixed.cost.idxmin()
            good = max(t.peak[j], t.peak[i]) <= cap + 1.0e-7
            saving = t.cost[i] - t.cost[j]
            row.update(
                status="breach"
                if not good
                else ("fixed" if not f.S[j] else ("gain" if saving > 0 else "loss")),
                base_X=f.X[i],
                base_target=f.target[i],
                base_peak=t.peak[i],
                fitgain=f.cost[i] - f.cost[j],
                gain=saving if good else np.nan,
            )
            if len(flex):
                fees = (f.cost[i] - flex.cost) / flex.S + 100
                jj = fees.idxmax()
                row.update(fee=fees[jj], fee_rate=f.S[jj], fee_target=f.target[jj])
            if cap == 5.6:
                row.update(lo=0.0, hi=0.0, same=saving, headroom=np.nan)
                if f.S[j]:
                    l, u = so.conf(obs[:, i] - obs[:, j])
                    same = (
                        t[(t.S == 0) & (t.X == 0) & (t.target == f.target[j])].cost.iloc[0]
                        - t.cost[j]
                    )
                    row.update(lo=l, hi=u, same=same, headroom=saving / f.S[j] + 100)
            out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    partial = "short" in sys.argv
    x = data()
    a = assemble(x, partial)
    print(
        a.query("cap==5.6")[
            [
                "net",
                "H",
                "w",
                "S",
                "theta",
                "base_target",
                "gain",
                "same",
                "lo",
                "hi",
                "fee",
                "headroom",
                "mass",
                "peak_test",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )
    if not partial:
        assert len(a) == 330 and len(x) == 997500
        a.to_csv(p / "decision.csv", index=False)
