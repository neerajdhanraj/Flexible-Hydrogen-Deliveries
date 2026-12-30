"""Sanity checks for the selection, the 13 lapse scenarios and indirect stock effects."""

from cases import *

a = pd.read_csv(here / "annual_selection.csv")
v = (
    pd.read_csv(here.parent / "fullcredit/final.csv")
    .query("net==240 and w==15 and H==2 and P==5.25")
    .iloc[0]
)
assert len(a) == 266 and a.peak.max() <= 5.25 + 1e-7
f = a[a.S == 0].sort_values(["cost", "X", "theta"]).iloc[0]
j = a.sort_values(["cost", "S", "X", "theta"]).iloc[0]
assert (f.theta, f.X, j.theta, j.S, j.X) == (v.fixedtheta, v.fixedX, v.plantheta, v.planS, v.planX)
print("Annual saving selection:", f.cost - j.cost)
print("All annual fit peaks below cap:", len(a))
df = pd.read_csv(here / "summary.csv")
assert df.fixed_breach.max() == df.breach.max() == 0
for (P, H), g in df.groupby(["P", "H"]):
    print("P H", P, H)
    print(
        g[g.missed == -1][
            [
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
    for mode in ["lapse", "no_flow"]:
        q = g[g.policy == mode]
        if len(q) == 0:
            continue
        assert list(sorted(q.missed)) == list(range(2003, 2016)) and q.gapinj.abs().max() == 0.0
        print(mode)
        print(
            q[["total_vs_restore", "gapem", "gapreg", "saving", "saving_vs_restore", "peak"]]
            .agg(["min", "median", "max"])
            .round(3)
        )
        assert q.peak.max() <= P + 1e-7
print("Done")
