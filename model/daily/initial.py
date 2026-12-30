"""Stress the two six-hour plans on paired fresh histories of forced outages."""

from daycost import *
import daycost as dc
import runpy
from types import SimpleNamespace

sys.path.insert(0, str(root.parent / "better"))
import forecast as f


def test(t, seed):
    if t == 2002:
        q, d = f.run(x, seed=seed, details=True)
        prod = q[beg:]
        forced = d[:, :, 11].copy()
    else:
        prod, d = f.run(x[beg:], seed=seed, year0=t, details=True)
        forced = np.r_[np.zeros((beg, 3)), d[:, :, 11]]
    del d
    pred = f.predict(est, forced, beg, len(x))
    z = SimpleNamespace(
        n=len(prod),
        years=range(len(prod) // 8760),
        pro=np.ascontiguousarray(prod),
        fc=np.ascontiguousarray(pred),
    )
    if seed < 1000:
        ref = profile(240, seed, t)
        np.testing.assert_array_equal(z.pro, ref.pro)
        np.testing.assert_array_equal(z.fc, ref.fc)
    res = []
    for stock in (24, 48, 72, 168):
        for S in [0, 100]:
            par = np.array(
                [
                    h,
                    15,
                    0.0,
                    6,
                    0.4,
                    S / 1000,
                    0.05,
                    0.075,
                    0.25,
                    4,
                    0.5,
                    500,
                    2,
                    0.375,
                    1,
                    1,
                    14,
                    5.25,
                    0.0,
                    stock,
                ]
            )
            y = np.zeros((len(z.years), 18))
            m = np.empty((z.n, 12))
            assert opening(z.n, z.pro, z.fc, par, y, m.ctypes.data) == 0
            assert abs(m[:, 0].sum()) + abs(m[-1, 2]) < 1e-7 and y[:, 7].max() <= 5.25 + 1e-7
            a = np.zeros((len(y), 11))
            assert not dc.lib(z.n, m, quota, 0, a)
            op = annual(y, S, 0, 15).mean() - 14000 * a[:, 3].mean()
            K = a[:, 5].max()
            # Independent check on the single-day stress and capacity.
            day = m[:, 8].reshape(-1, 24).sum(1)
            assert abs(a[:, 3].sum() - np.maximum(0.0, day - quota).sum()) < 1.0e-6
            assert abs(a[:, 3].sum() - a[:, 4].sum() - a[-1, 7]) < 1.0e-6
            port = a[:, 6].max()
            ok = K <= install[S] + 1e-7 and port < 1e-7 and a[-1, 7] < 1e-7
            res.append(
                dict(
                    start=t,
                    stock=stock,
                    seed=seed,
                    S=S,
                    installed=install[S],
                    need=K,
                    port=port,
                    terminal=a[-1, 7],
                    peak_day=day.max(),
                    day_excess=(day > quota + 1.0e-7).sum(),
                    peak_year=t + np.argmax(day) // 365,
                    day_of_year=1 + np.argmax(day) % 365,
                    ok=ok,
                    paid=op + unit * (4 * h + install[S]) if ok else np.nan,
                )
            )
    return res


if __name__ == "__main__":
    compile_cpp()
    opening = runpy.run_path(str(root.parent / "supplyrisk" / "opening.py"))["build"]()
    known = pd.concat([pd.read_csv(p) for p in (root / "runs").glob("6_*_2002.csv")])
    install = (
        known.query("rule=='limited' and target==0.375 and active==0")
        .groupby("S")
        .K.max()
        .to_dict()
    )
    for t in [2002]:
        beg = (min(t, 2017) - 1980) * 8760
        past = f.load("wind240_mw")[:beg]
        if t == 2018:
            rec = f.load("actual240_mw")
            x = np.r_[past, rec[-17520:]]
            x[beg - 6 : beg] = rec[-17526:-17520]
        else:
            x = f.load("wind240_mw")[: 37 * 8760]
        est = f.analog(x, f.mixes(past), beg, len(x))
        rows = []
        for s in ([501] if t == 2018 else [7, 23, 42, 77, 99]) + list(range(1001, 1051)):
            rows.extend(test(t, s))
            if s % 10 == 0:
                print(t, s, flush=True)
        b = pd.DataFrame(rows)
        b.to_csv(root / "initial.csv", index=False)
        u = b.query("seed>=1001")
        print(
            u.groupby(["stock", "S"]).agg(
                dict(ok="sum", need="max", day_excess="sum", port="max", terminal="max")
            )
        )
        q = u.query("stock==48").pivot(index="seed", columns="S", values="paid").dropna()
        v = q[0] - q[100]
        print(t, len(v), v.mean(), v.min(), v.max(), (v > 0).sum(), flush=True)
