import os

"""Daily service frontier, maintaining every original order. Hourly mass in tonnes."""
from alternatives import *


def volume(t):
    n, s, year = t
    z = profile(n, s, year)
    rows = []
    for mode, S in [("full", 0), ("full", 75), ("static", 0)]:
        if mode == "full":
            y, d = calc(z, 2, 0.7875, S, 0, 5.25, 15, True, 1.0)
        else:
            y, d = st.control(z, 2, 0.7875, P - h, True)
        E = d[:, 8]
        dc = np.diff(d[:, 2], prepend=0.0)
        # Every reset uses UTC, the last day closes at 24:00.
        A = E.reshape(-1, 24).cumsum(axis=1)
        refill = np.where(dc >= -1e-10, np.minimum(d[:, 4], 5.6 - dc), 0.0).clip(min=0.0)
        for q in np.r_[np.arange(0, 40.01, 0.5), 10.396458393468299]:
            u = np.diff((A - q).clip(min=0.0), axis=1, prepend=0.0).ravel()
            assert (
                np.max(np.abs((E - u).reshape(-1, 24).sum(axis=1) - np.minimum(A[:, -1], q))) < 1e-7
            )
            err = np.max(u - np.where(dc <= 1e-10, 5.6 + dc, 0.0))
            cum = (u - refill).cumsum()
            debt = cum - np.minimum.accumulate(np.minimum(0, cum))
            used = refill.clip(max=np.r_[0, debt[:-1]])
            assert abs(used.sum() - u.sum() + debt[-1]) < 1e-5
            assert np.max(abs(np.diff(debt, prepend=0.0) - u + used)) < 1e-6
            rows.append(
                dict(
                    start=year,
                    net=n,
                    seed=s,
                    mode=mode,
                    S=S,
                    Q=q,
                    maxneed=debt.max(),
                    port=err,
                    terminal=debt[-1],
                    draw=u.sum() / len(y),
                    days=sum(A[:, -1] > q + 1e-7),
                )
            )
    return rows


if __name__ == "__main__":
    st.cc = st.build()
    tasks = [
        (n, s, y)
        for n, y in ((240, 1992), (240, 2002), (240, 2010), (635, 2010))
        for s in sorted(seeds)
    ]
    with Pool(min(4, int(os.environ.get("H2_JOBS", "4")))) as pool:
        d = pool.map(volume, tasks)
    a = pd.DataFrame(z for r in d for z in r)
    b = (
        a.groupby(["start", "net", "mode", "S", "Q"])
        .agg(dict(maxneed="max", port="max", terminal="max", draw="mean", days="sum"))
        .reset_index()
    )
    b["available"] = (b.port <= 1e-7) & (b.terminal <= 1e-7)
    b.to_csv(here / "quota_curve.csv", index=False)
    print(b[(b.Q > 10) & (b.Q < 10.5)].round(4).to_string(index=False))
    print("unavailable", len(b[~b.available]))
