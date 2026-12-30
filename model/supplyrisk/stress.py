"""Test emergency service commitments, matched storage controls, and firm-rate erosion."""

import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
import sys, subprocess
import numpy as np, pandas as pd
import ctypes as c

p = Path(__file__).resolve().parent
sys.path.insert(0, str(p.parent / "secure"))
from choices import annual, profile, seeds, h, calc, targets, lib

tol = 1e-7
caps = [4.0, 5.25]
short = {4.0: 3.375, 5.25: 4.5}
ref = (
    pd.read_csv(p.parent / "fullcredit/final.csv").query("net==240 and w==15").set_index(["P", "H"])
)
original = (
    pd.read_csv(p.parent / "resample/margins.csv")
    .query("net==240 and w==15 and margin==0")
    .set_index(["cap", "H"])
)


def build():
    src = p.parent / "secure/secure.cpp"
    so = p / "static.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            "-DINJECTION_LIMIT",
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


def control(z, H, theta, I, detail=False):
    par = np.array(
        [h, 15, 0, H, 0.4, 0, 0.05, 0.075, 0.25, 4, 0.5, 500, 2, theta, 1, 1, 14, -1, 0, I]
    )
    out = np.zeros((len(z.years), 18))
    m = np.empty((z.n, 12)) if detail else None
    assert cc(z.n, z.pro, z.fc, par, out, m.ctypes.data if detail else None) == 0
    if detail:
        assert m[:, 0].max() <= I + tol
        if I == 0:
            assert np.max(np.abs(m[:, 0])) < tol
    return out, m


def vec(y, m, z, P, Pmin, H, S, X):
    n, Y, b, q, L = m.T[:5]
    e = m[:, 8]
    start = np.r_[0, b[:-1]]
    np.testing.assert_allclose(z.pro + Y + q + e - n - h - L, b - start, atol=1e-7, rtol=0.0)
    assert abs(np.sum(n)) < tol and abs(b[-1]) < tol
    assert np.max(np.abs(Y.reshape(-1, 8760).sum(axis=1))) < tol
    assert b.max() <= H * h + tol and b.min() >= -tol
    # Frozen orders and common states: no feasible continuation after a gap is assumed.
    inj = n.clip(min=0)
    shortage = e.clip(min=Pmin) - Pmin
    net = (e - inj).clip(min=0.0)

    def rolling(x, d):
        cs = np.r_[0.0, np.cumsum(x)]
        return cs[d:] - cs[:-d]

    r24 = rolling(e, 24)
    # The daily stress test resets at 00:00 UTC; the moving-window maximum does not.
    daily = e.reshape(-1, 24).sum(axis=1)
    yr = len(z.years)
    bas = annual(y, S, X, 15)
    assert abs(y[:, 1].sum() - e.sum()) < tol
    j = int(np.argmax(e))
    d = int(np.argmax(r24))
    a = dict(
        ny=yr,
        bill=bas.mean(),
        peak=e.max(),
        excess_hrs=(e > P + tol).sum(),
        reg=q.sum() / yr,
        emergency=e.sum() / yr,
        cav_in=inj.sum() / yr,
        need_hrs=(e > tol).sum() / yr,
        interruption_refinery_lb=net.sum() / yr,
        ref_hrs=(net > tol).sum() / yr,
        interrupted_at_peak_min_refinery=net[j],
        peak_inj=inj[j],
        worst_min_refinery=net.max(),
        peak_index=j,
        peak6=rolling(e, 6).max(),
        peak24=r24.max(),
        peak24_index=d,
        peak24_refinery=rolling(net, 24).max(),
        daymax=daily.max(),
        days_used=(daily > tol).sum() / yr,
        derate_hrs=(shortage > tol).sum(),
        derate_mass=shortage.sum(),
        derate_refinery_lb=(shortage - inj).clip(min=0).sum(),
    )
    for cap in (4, 8, 12, 16, 24, 48):
        xx = (daily - cap).clip(min=0)
        a[f"days_{cap}"] = (xx > tol).sum()
        a[f"years_{cap}"] = (xx.reshape(-1, 365).max(axis=1) > tol).sum()
        a[f"tonnes_{cap}"] = xx.sum()
    return a


def simulate():
    train = [profile(240, seed, 1992) for seed in sorted(seeds)]
    test = [profile(240, seed, 2002) for seed in sorted(seeds)]
    rows = []
    choices = []
    for P in caps:
        R = short[P]
        for H in [2, 4]:
            alt = ref.loc[(R, H)]
            r = ref.loc[(P, H)]
            m = original.loc[(P, H)]
            plans = [
                ("guard", P, r.plantheta, r.planS, r.planX),
                ("fixed", P, r.fixedtheta, 0, r.fixedX),
                ("derate", R, alt.plantheta, alt.planS, alt.planX),
                ("derate_fixed", R, alt.fixedtheta, 0, alt.fixedX),
                ("adapt", R, r.plantheta, r.planS, r.planX),
                ("adapt_fixed", R, r.fixedtheta, 0, r.fixedX),
            ]
            if m.status != "empty":
                plans.extend(
                    [
                        ("screen", -1, m.theta, m.S, m.X),
                        ("screen_fixed", -1, m.base_target, 0.0, m.base_X),
                    ]
                )
            for label, I, options in [("simple", P - h, targets), ("idle", 0.0, [0.5])]:
                trial = []
                for f in options:
                    arr = np.stack([control(z, H, f, I)[0] for z in train])
                    peak = arr[:, :, 7].max()
                    assert peak <= P + tol
                    cost = annual(arr, 0, 0, 15).mean()
                    choices.append(dict(P=P, H=H, rule=label, theta=f, train_bill=cost, peak=peak))
                    trial.append((cost, f))
                plans.append((label, -1, min(trial)[1], 0, 0))
            for label, run, f, S, X in plans:
                out = []
                for seed, z in zip(sorted(seeds), test):
                    if label in ("simple", "idle"):
                        y, d = control(z, H, f, P - h if label == "simple" else 0.0, True)
                    else:
                        y, d = calc(z, H, f, S, X, run, 15, detail=True, user=1.0)
                    v = vec(y, d, z, P, R, H, S, X)
                    if "screen" not in label:
                        assert v["peak"] <= P + tol
                    if label.startswith(("adapt", "derate")):
                        assert v["peak"] <= R + tol
                    out.append(v["bill"])
                    rows.append(
                        dict(P=P, H=H, derated=R, rule=label, seed=seed, target=f, S=S, X=X, **v)
                    )
                if label in ("guard", "fixed", "derate", "derate_fixed"):
                    exp = alt if label.startswith("derate") else r
                    observed = exp.basecost if "fixed" in label else exp.optcost
                    assert abs(np.mean(out) - observed) < 0.01
                if label.startswith("screen"):
                    assert (
                        abs(
                            max(x["peak"] for x in rows[-5:])
                            - (m.base_peak if "fixed" in label else m.peak_test)
                        )
                        < 1e-6
                    )
                print(P, H, label, "done", flush=True)
    pd.DataFrame(rows).to_csv(p / "paths.csv", index=False)
    pd.DataFrame(choices).to_csv(p / "control_training.csv", index=False)


def summarize():
    df = pd.read_csv(p / "paths.csv")
    dy = df.groupby(["P", "H", "rule"])
    sums = dy.mean(numeric_only=True)
    sums = sums.drop(
        columns=[
            "seed",
            "peak_index",
            "peak24_index",
            "peak_inj",
            "interrupted_at_peak_min_refinery",
        ]
    )
    for col in ("peak", "peak6", "peak24", "daymax", "peak24_refinery", "worst_min_refinery"):
        sums[col] = dy[col].max()
    for col in (
        "excess_hrs",
        "derate_hrs",
        "derate_mass",
        "derate_refinery_lb",
        *[s for s in df if s.startswith(("tonnes_", "years_", "days_")) and s != "days_used"],
    ):
        sums[col] = dy[col].sum()
    sums.loc[sums.excess_hrs > 0, "bill"] = np.nan
    sums.to_csv(p / "summary.csv")
    print(
        sums[
            [
                "S",
                "target",
                "bill",
                "peak",
                "emergency",
                "interruption_refinery_lb",
                "peak6",
                "peak24",
                "daymax",
                "days_8",
                "years_8",
                "days_12",
                "years_12",
                "derate_hrs",
                "derate_mass",
                "derate_refinery_lb",
            ]
        ]
        .round(3)
        .to_string()
    )


if __name__ == "__main__":
    cc = build()
    simulate()
    summarize()
