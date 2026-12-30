import os

"""Allow storage volume to enter ordinary dispatch, as well as emergency reserve."""
import daycost as sim
from daycost import *
from choices import targets, d
from time import monotonic


def solve(task):
    H, s, t = task
    start = monotonic()
    cache = root / "extended" / f"{H}_{s}_{t}.csv"
    if cache.exists():
        return
    z = profile(240, s, t)
    rows = []
    for f in targets:
        for rule in ["cap", "full", "limited"]:
            for S, X in d.offers:
                if (S in (0, 75, 100) and X == 0) or (rule == "cap" and S):
                    continue
                if rule == "cap":
                    par = np.array(
                        [
                            h,
                            15,
                            X / 1000,
                            H,
                            0.4,
                            0,
                            0.05,
                            0.075,
                            0.25,
                            4,
                            0.5,
                            500,
                            2,
                            f,
                            1,
                            1,
                            14,
                            -1,
                            0,
                            5.25 - h,
                        ]
                    )
                    y = np.zeros((len(z.years), 18))
                    m = np.empty((z.n, 12))
                    assert st.cc(z.n, z.pro, z.fc, par, y, m.ctypes.data) == 0
                else:
                    y, m = calc(z, H, f, S, X, 5.25, 15, True, float(rule == "full"))
                assert y[:, 7].max() <= 5.25 + 1e-7 and abs(m[:, 0].sum()) + abs(m[-1, 2]) < 1e-7
                base = annual(y, S, X, 15).mean()
                for active in (0, 1):
                    a = np.zeros((len(y), 11))
                    assert not sim.lib(z.n, m, quota, active, a)
                    cost = (
                        base
                        + 5000 * a[:, 0].mean()
                        + 15000 * (a[:, 1] - y[:, 1]).mean()
                        - 1000 * (a[:, 2] - y[:, 2]).mean()
                    )
                    assert abs(a[:, 3].sum() - a[:, 4].sum() - a[-1, 7]) < 1e-6
                    rows.append(
                        [
                            t,
                            s,
                            H,
                            f,
                            rule,
                            S,
                            X,
                            active,
                            cost,
                            base,
                            a[:, 5].max(),
                            a[:, 6].max(),
                            a[-1, 7],
                            a[:, 3].mean(),
                        ]
                    )
    df = pd.DataFrame(
        rows,
        columns=[
            "start",
            "seed",
            "H",
            "target",
            "rule",
            "S",
            "X",
            "active",
            "operating",
            "base",
            "K",
            "port",
            "end",
            "draw",
        ],
    )
    df.to_csv(cache, index=False)
    print(task, round(monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    compile_cpp()
    (root / "extended").mkdir(exist_ok=True)
    tasks = [
        (H, s, t)
        for t in (2002, 1992, 2018)
        for H in (2, 3, 4, 5, 6, 7, 8)
        for s in (sorted(seeds) if t != 2018 else range(501, 506))
    ]
    with Pool(min(7, int(os.environ.get("H2_JOBS", "4")))) as pool:
        pool.map(solve, tasks, chunksize=1)
