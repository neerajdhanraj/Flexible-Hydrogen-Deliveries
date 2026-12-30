"""Check the daily constraint against alternative opening and closing cavern stocks."""

from stress import *


def build():
    src = p.parent / "secure/secure.cpp"
    so = p / "opening.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            "-DSTART_INVENTORY",
            str(src),
            "-o",
            str(so),
        ],
        check=True,
    )
    obj = c.CDLL(str(so)).dispatch_capped
    obj.argtypes = lib.dispatch_capped.argtypes
    obj.restype = c.c_int
    return obj


def run():
    cc = build()
    P = 5.25
    H = 2
    Q = (
        pd.read_csv(p / "quota.csv")
        .query("P==5.25 and H==2 and start==2002 and rule=='guard'")
        .Q.item()
    )
    rows = []
    for seed in sorted(seeds):
        z = profile(240, seed, 2002)
        for stock in [24, 48, 72]:
            for S in (0, 75):
                par = np.array(
                    [
                        h,
                        15,
                        0,
                        H,
                        0.4,
                        S / 1000,
                        0.05,
                        0.075,
                        0.25,
                        4,
                        0.5,
                        500,
                        2,
                        0.7875,
                        1,
                        1,
                        14,
                        P,
                        1,
                        stock,
                    ]
                )
                out = np.zeros((len(z.years), 18))
                mat = np.empty((z.n, 12))
                assert cc(z.n, z.pro, z.fc, par, out, mat.ctypes.data) == 0
                v = vec(out, mat, z, P, 4.5, H, S, 0)
                assert v["peak"] <= P + tol
                e = mat[:, 8]
                day = e.reshape(-1, 24).sum(1)
                for omit in [0, 1]:
                    u = e[omit * 8760 :]
                    x = day[omit * 365 :]
                    excess = (x - Q).clip(min=0.0)
                    cum = np.r_[0.0, np.cumsum(u)]
                    rows.append(
                        dict(
                            stock=stock,
                            S=S,
                            seed=seed,
                            years=len(x) // 365,
                            days=(excess > tol).sum(),
                            breach_years=(excess.reshape(-1, 365).max(1) > tol).sum(),
                            excess=excess.sum(),
                            Q=Q,
                            daymax=x.max(),
                            rolling=(cum[24:] - cum[:-24]).max(),
                            bill=annual(out, S, 0, 15)[omit:].mean(),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(p / "opening_paths.csv", index=False)
    agg = df.groupby(["stock", "years", "S"]).agg(
        days=("days", "sum"),
        breach_years=("breach_years", "sum"),
        excess=("excess", "sum"),
        daymax=("daymax", "max"),
        rolling=("rolling", "max"),
        bill=("bill", "mean"),
    )
    agg["saving"] = agg.groupby(level=[0, 1]).bill.transform("first") - agg.bill
    agg.to_csv(p / "opening.csv")
    print(agg.round(3).to_string())


if __name__ == "__main__":
    run()
