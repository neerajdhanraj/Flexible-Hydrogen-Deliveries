import os

"""Allow storage volume to enter ordinary dispatch, as well as emergency reserve."""
import daycost as sim
from daycost import *
from choices import targets
from time import monotonic


def solve(task):
    H, s, t = task
    start = monotonic()
    cache = root / "runs" / f"{H}_{s}_{t}.csv"
    if cache.exists():
        return
    z = profile(240, s, t)
    rows = []
    for f in targets:
        for rule in ["cap", "full", "limited"]:
            for S in [0] if rule == "cap" else [0, 75, 100]:
                if rule == "cap":
                    y, m = st.control(z, H, f, 5.25 - h, True)
                else:
                    y, m = calc(z, H, f, S, 0, 5.25, 15, True, float(rule == "full"))
                assert y[:, 7].max() <= 5.25 + 1e-7 and abs(m[:, 0].sum()) + abs(m[-1, 2]) < 1e-7
                base = annual(y, S, 0, 15).mean()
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
    (root / "runs").mkdir(exist_ok=True)
    tasks = [
        (H, s, t)
        for t in (1992, 2002, 2018)
        for H in (2, 3, 4, 5, 6, 7, 8)
        for s in (sorted(seeds) if t != 2018 else range(501, 506))
    ]
    with Pool(min(5, int(os.environ.get("H2_JOBS", "4")))) as pool:
        pool.map(solve, tasks, chunksize=1)
