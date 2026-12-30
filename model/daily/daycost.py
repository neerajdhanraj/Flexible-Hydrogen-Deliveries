"""Re-run the previously selected schedules and settle hourly and daily service."""

from pathlib import Path
import os, sys, ctypes as ct, subprocess

for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = "1"
root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent / "tariff"))
from alternatives import profile, seeds, h, calc, annual, st, np, pd, Pool

quota = 10.396458393468299
unit = 33.33 * 9703 * (0.05 / (1 - 1.05**-25) + 0.03)
plans = [("cap", 0, -1), ("regular", 0, 1), ("flex75", 75, 1), ("flex100", 100, 0)]


def compile_cpp():
    global lib
    st.cc = st.build()
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            str(root / "settle.cpp"),
            "-o",
            str(root / "settle.so"),
        ],
        check=True,
    )
    lib = ct.CDLL(str(root / "settle.so")).settle
    a = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.argtypes = [ct.c_int, a, ct.c_double, ct.c_int, a]
    lib.restype = ct.c_int


def hourly(t):
    n, s, year = t
    z = profile(n, s, year)
    rows = []
    for plan, S, c in plans:
        if c < 0:
            y, m = st.control(z, 2, 0.7875, 5.25 - h, True)
        else:
            y, m = calc(z, 2, 0.7875, S, 0, 5.25, 15, True, c)
        assert y[:, 7].max() <= 5.25 + 1e-7
        assert abs(m[:, 0].sum()) + abs(m[-1, 2]) < 1e-7
        assert np.max(abs(m[:, 1].reshape(-1, 8760).sum(axis=1))) < 1e-7
        assert np.max(abs(m[1:, 3] - m[:-1, 9])) < 1e-7
        np.testing.assert_allclose(
            z.pro + m[:, 1] + m[:, 3] + m[:, 8] - m[:, 0] - h - m[:, 4],
            np.diff(m[:, 2], prepend=0.0),
            atol=1e-7,
            rtol=0.0,
        )
        base = annual(y, S, 0, 15)
        for V in [0, 5, 8, 10, quota, 12, 15, 20, 25, 30, 35, 40]:
            for active in (0, 1):
                a = np.zeros((len(y), 11))
                assert not lib(z.n, m, V, active, a)
                cost = (
                    base + 5000 * a[:, 0] + 15000 * (a[:, 1] - y[:, 1]) - 1000 * (a[:, 2] - y[:, 2])
                )
                assert a[:, 8].max() <= V + 1e-7
                assert abs(a[:, 3].sum() - a[:, 4].sum() - a[-1, 7]) < 1e-6
                np.testing.assert_allclose(
                    cost,
                    base
                    + 4000 * a[:, 0]
                    + 14000 * (a[:, 1] - y[:, 1])
                    - 1000 * np.diff(a[:, 7], prepend=0.0),
                    atol=1e-5,
                    rtol=0.0,
                )
                for j, yr in enumerate(z.years):
                    rows.append(
                        [year, n, s, plan, V, active, yr, base[j], cost[j], y[j, 1], y[j, 2], *a[j]]
                    )
    return rows


def evaluate():
    tasks = [
        (n, s, t)
        for n, t in ((240, 1992), (240, 2002), (240, 2018), (120, 2010), (240, 2010), (635, 2010))
        for s in (sorted(seeds) if t != 2018 else range(501, 506))
    ]
    compile_cpp()
    with Pool(min(4, int(os.environ.get("H2_JOBS", "4")))) as pool:
        rows = pool.map(hourly, tasks)
    group = ["start", "net", "plan", "V", "active"]
    df = pd.DataFrame(
        [v for row in rows for v in row],
        columns=[
            "start",
            "net",
            "seed",
            "plan",
            "V",
            "active",
            "year",
            "base",
            "cost",
            "old_E",
            "old_sales",
            "add",
            "bought",
            "sales",
            "draw",
            "fill",
            "capacity",
            "port",
            "end",
            "peakday",
            "regularmax",
            "emergencymax",
        ],
    )
    df.to_csv(root / "annual.csv", index=False)
    a = df.groupby(group).agg(
        {
            i: (
                "max"
                if i in ["capacity", "port", "peakday", "regularmax", "emergencymax"]
                else "mean"
            )
            for i in df.columns[7:]
            if i != "end"
        }
    )
    a["end"] = df.groupby(group + ["seed"]).end.last().groupby(level=group).max()
    a["feasible"] = (a.port <= 1e-7) & (a.end <= 1e-7)
    a["new"] = a.cost + unit * a.capacity
    a.loc[~a.feasible, ["new", "cost"]] = np.nan
    a = a.reset_index()
    a.to_csv(root / "accounts.csv", index=False)
    prior = pd.read_csv(root.parent / "tariff/alternatives.csv")
    for r in a[(a.active == 0) & np.isclose(a.V, quota)].itertuples():
        rule = {"regular": "full", "cap": "static", "flex75": "full", "flex100": "limited"}[r.plan]
        S = {"flex75": 75, "flex100": 100}.get(r.plan, 0)
        old = prior[
            (prior.start == r.start) & (prior.net == r.net) & (prior.rule == rule) & (prior.S == S)
        ].iloc[0]
        np.testing.assert_allclose(
            [r.base, r.capacity, r.draw, r.cost],
            [old["mean"], old.reserve, old.draw, old["mean"] - 14000 * old.draw],
            atol=1e-5,
            rtol=0.0,
        )
    print("Verified %d annual accounts and static recharge trajectories." % len(df))


if __name__ == "__main__":
    evaluate()
