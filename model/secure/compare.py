from pathlib import Path
import pandas as pd, numpy as np

p = Path(__file__).resolve().parent


def join():
    z = pd.read_csv(p / "final.csv")
    a = pd.read_csv(p.parent / "resample/margins.csv").rename(columns={"cap": "P"})
    t = pd.read_csv(p / "transfer.csv")
    key = ["w", "P", "net", "H"]
    for frame in (z, a, t):
        frame["w"] = frame["w"].astype(float)
    g = z.merge(
        t[t.rule == "guard"][key + ["gain"]].rename(columns={"gain": "transfer"}),
        on=key,
        validate="one_to_one",
    )
    assert len(g) == 48
    m = g.merge(a, on=key, suffixes=("", "_old"), validate="one_to_many")
    m["costchange"] = m.optcost - m.selected_bill
    return g, m


if __name__ == "__main__":
    g, m = join()
    r = m[m.w == 15]
    print(pd.crosstab(r.margin, r.status))
    print(
        r[r.status.isin(["fixed", "gain", "loss"])]
        .groupby("margin")
        .costchange.agg(["min", "mean", "median", "max", "size"])
    )
    a = g[g.w == 15]
    print(
        a[
            [
                "net",
                "H",
                "P",
                "planS",
                "planX",
                "fixedX",
                "gain",
                "common",
                "transfer",
                "optpeak",
                "optcost",
            ]
        ]
        .round(2)
        .sort_values(["net", "H", "P"])
        .to_string(index=False)
    )
    for col in ["gain", "transfer"]:
        print(col, (a[col] > 1e-5).sum(), (a[col] < -1e-5).sum(), (a[col].abs() <= 1e-5).sum())
    print(
        g[g.blo.notna()][
            [
                "P",
                "H",
                "w",
                "planS",
                "fee",
                "gain",
                "lo",
                "hi",
                "blo",
                "bhi",
                "loss",
                "freq",
                "lowNeutral",
                "highNeutral",
                "transfer",
            ]
        ]
        .round(1)
        .to_string(index=False)
    )
    m.to_csv(p / "comparison.csv", index=False)
