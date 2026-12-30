"""Exact breakpoints in spare storage capacity for the restricted four-plan menu."""

from pathlib import Path
import pandas as pd, numpy as np

p = Path(__file__).resolve().parent
unit = 33.33 * 9703 * (0.05 / (1 - 1.05**-25) + 0.03)
d = pd.read_csv(p / "accounts.csv").query("10<V<11 and feasible==True").copy()


def winners(t, k):
    a = t.copy()
    a["bill"] = a.cost + unit * (a.capacity - k).clip(lower=0)
    a = a.sort_values(["bill", "active", "plan"])
    ind = a.drop_duplicates("plan").set_index("plan")
    fix = a[a.plan.isin(["cap", "regular"])].iloc[0]
    best = a.iloc[0]
    return [
        fix.plan,
        int(fix.active),
        best.plan,
        int(best.active),
        fix.bill - ind.loc["flex75", "bill"],
        fix.bill - ind.loc["flex100", "bill"],
    ]


def segments(t):
    cuts = sorted(set([0.0, 70.0] + t.capacity.tolist()))
    cand = set(cuts)
    for lo, hi in zip(cuts, cuts[1:]):
        if hi - lo < 1e-10:
            continue
        for u in t.itertuples():
            if u.capacity > lo:
                continue
            for v in t.itertuples():
                if v.capacity < hi:
                    continue
                x = (v.cost - u.cost) / unit + v.capacity
                if lo + 1e-10 < x < hi - 1e-10:
                    cand.add(x)
    pts = sorted(cand)
    out = []
    for lo, hi in zip(pts, pts[1:]):
        if hi - lo < 1e-9:
            continue
        w = winners(t, (lo + hi) / 2)
        if out and out[-1][2:] == w[:4]:
            out[-1][1] = hi
        else:
            out.append([lo, hi, *w[:4]])
    return out, pts


if __name__ == "__main__":
    results = []
    lines = []
    for (t, n), g in d.groupby(["start", "net"]):
        seg, pts = segments(g)
        results.extend([[t, n, *z] for z in seg])
        lines.extend([[t, n, x, *winners(g, x)] for x in pts])
    q = pd.DataFrame(
        results, columns=["start", "net", "left", "right", "fixed", "fixadd", "winner", "extra"]
    )
    q.to_csv(p / "intervals.csv", index=False)
    pd.DataFrame(
        lines,
        columns=[
            "start",
            "net",
            "spare",
            "fixed",
            "fixadd",
            "winner",
            "extra",
            "gain75",
            "gain100",
        ],
    ).to_csv(p / "breakpoints.csv", index=False)
    print(q.query("start==2002 or net==635").round(4).to_string(index=False))
