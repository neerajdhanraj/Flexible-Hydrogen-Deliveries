"""Calibrate a physical daily volume limit only on the years used for contract choice."""

from stress import *


def run():
    rows = []
    for P in caps:
        for H in (2, 4):
            r = ref.loc[(P, H)]
            for y, group in [(1992, sorted(seeds)), (2002, sorted(seeds)), (2018, range(501, 506))]:
                for seed in group:
                    z = profile(240, seed, y)
                    for rule, f, S, X in [
                        ("guard", r.plantheta, r.planS, r.planX),
                        ("fixed", r.fixedtheta, 0, r.fixedX),
                    ]:
                        annual_out, m = calc(z, H, f, S, X, P, 15, detail=True, user=1.0)
                        n = m[:, 0]
                        e = m[:, 8]
                        assert e.max() <= P + 1.0e-7
                        daily = e.reshape(-1, 24).sum(1)
                        net = (e - n.clip(min=0)).clip(min=0).reshape(-1, 24).sum(1)
                        cs = np.r_[0.0, np.cumsum(e)]
                        w = cs[24:] - cs[:-24]
                        if y == 1992:
                            Q = W = np.inf
                        else:
                            train = [
                                x
                                for x in rows
                                if x["P"] == P and x["H"] == H and x["start"] == 1992
                            ]
                            assert len(train) == 10
                            Q = max(x["peakday"] for x in train)
                            W = max(x["peak24"] for x in train)
                        gap = (daily - Q).clip(min=0.0)
                        netgap = (net - Q).clip(min=0.0)
                        j = int(np.argmax(daily))
                        rows.append(
                            dict(
                                P=P,
                                H=H,
                                start=y,
                                seed=seed,
                                rule=rule,
                                S=S,
                                Q=Q,
                                W=W,
                                peakday=daily.max(),
                                peak24=w.max(),
                                peakday_min_ref=net.max(),
                                day_count=int((gap > tol).sum()),
                                year_count=int((gap.reshape(-1, 365).max(1) > tol).sum()),
                                excess=gap.sum(),
                                index=j,
                                year=y + j // 365,
                                dayofyear=1 + j % 365,
                                netgap_lower=netgap.sum(),
                                rolling_bad=int((w > W + tol).sum()),
                            )
                        )
    df = pd.DataFrame(rows)
    df.to_csv(p / "quota_paths.csv", index=False)
    qt = (
        df[df.start > 1992]
        .groupby(["P", "H", "start", "rule"])
        .agg(
            Q=("Q", "first"),
            W=("W", "first"),
            peakday=("peakday", "max"),
            peak24=("peak24", "max"),
            peakday_min_ref=("peakday_min_ref", "max"),
            day_count=("day_count", "sum"),
            year_count=("year_count", "sum"),
            excess=("excess", "sum"),
            netgap_lower=("netgap_lower", "sum"),
            rolling_bad=("rolling_bad", "sum"),
        )
    )
    qt.to_csv(p / "quota.csv")
    print(qt.round(4).to_string())


if __name__ == "__main__":
    run()
