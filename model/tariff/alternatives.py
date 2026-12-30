import os

"""Cross-check the central plans under different order rules, with identical inputs."""
from purchase import *

sys.path.insert(0, str(here.parent / "supplyrisk"))
import stress as st


def run(t):
    n, s, year = t
    z = profile(n, s, year)
    a = []
    for tag, S, c0 in [
        ("limited", 0, 0),
        ("limited", 100, 0),
        ("full", 0, 1),
        ("full", 75, 1),
        ("static", 0, -1),
    ]:
        if c0 >= 0:
            out, d = calc(z, 2, 0.7875, S, 0, 5.25, 15, True, c0)
        else:
            out, d = st.control(z, 2, 0.7875, P - h, True)
        assert out[:, 7].max() <= P + 1e-7
        q = 10.396458393468299
        E = d[:, 8]
        cum = E.reshape(-1, 24).cumsum(axis=1)
        gap = np.diff(np.maximum(0, cum - q), axis=1, prepend=0.0).ravel()
        delta = np.diff(d[:, 2], prepend=0.0)
        refill = np.where(delta >= -1.0e-9, np.minimum(d[:, 4], 5.6 - delta), 0.0)
        refill = refill.clip(min=0)
        shortage = np.maximum(0, gap - np.where(delta <= 1e-9, 5.6 + delta, 0.0))
        rho = (gap - refill).cumsum()
        r = rho - np.minimum.accumulate(np.minimum(rho, 0))
        assert not ((gap > 1e-7) & (refill > 1e-7)).any()
        v = dict(
            net=n,
            start=year,
            seed=s,
            rule=tag,
            S=S,
            mean=annual(out, S, 0, 15).mean(),
            peak=out[:, 7].max(),
            em=out[:, 1].mean(),
            reg=out[:, 0].mean(),
            inj=out[:, 3].mean(),
            day=cum[:, -1].max(),
            days_failed=(cum[:, -1] > q + 1e-7).sum(),
            maxgap=gap.max(),
            reserve=r.max(),
            share_error=shortage.max(),
            terminal=r[-1],
            draw=gap.sum() / len(out),
        )
        a.append(v)
    return a


if __name__ == "__main__":
    st.cc = st.build()
    tasks = [
        (n, s, year)
        for n, year in [
            (240, 1992),
            (240, 2002),
            (240, 2018),
            (120, 2010),
            (240, 2010),
            (635, 2010),
        ]
        for s in (sorted(seeds) if year != 2018 else range(501, 506))
    ]
    with Pool(min(3, int(os.environ.get("H2_JOBS", "4")))) as pool:
        data = pool.map(run, tasks)
    a = pd.DataFrame(row for hist in data for row in hist)
    a.to_csv(here / "alternative_paths.csv", index=False)
    b = (
        a.groupby(["start", "net", "rule", "S"])
        .agg(
            dict(
                mean="mean",
                peak="max",
                em="mean",
                reg="mean",
                inj="mean",
                day="max",
                days_failed="sum",
                maxgap="max",
                reserve="max",
                share_error="max",
                terminal="max",
                draw="mean",
            )
        )
        .reset_index()
    )
    b["vs_static"] = (
        b.set_index(["start", "net"]).index.map(
            b[b.rule == "static"].set_index(["start", "net"])["mean"]
        )
        - b["mean"]
    )
    b.to_csv(here / "alternatives.csv", index=False)
    print(b.round(3).to_string(index=False))
