"""Generate the reference-price annual accounts for screening past peaks.

The predictor has already been fitted separately for each period. The input to
the order model is the complete issuance matrix, including two initial issues.
"""

from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace
import os
import sys

import numpy as np

p = Path(__file__).resolve().parent
root = p.parent
sys.path.insert(0, str(root / "recourse"))
import backup

reuse = os.environ.get("REUSE_HOURLY") == "1"
h = 30000 / 8760
gap = 1000 * (h - 3.375)
rates = [0, 2.5, 5, 7.5, 10, 12.5, 15, 20, 25, 30, 37.5, gap, 75, 100]
seeds = [42, 7, 23, 77, 99]
targets = [0.5, 0.625, 0.75, 0.825, 0.875, 0.925, 1.0]
additional = [0.25, 0.375, 0.5625, 0.6875, 0.7875, 0.95, 0.975]
offers = [(s, 0.0) for s in rates] + [(0.0, x) for x in [2.5, 5, 12.5, 25, gap]]
cols = "net seed year H target S X".split() + backup.annual_columns
# Dispatch uses purchase prices net of forgone sale revenue (EUR 1/kg).
terms = dict(cap=1, lead=1, v=4, emergency=14)


def profile(n, seed, start):
    end = {1992: 2001, 2002: 2016}[start]
    years = np.arange(start, end + 1)
    tag = "base" if seed == 42 else f"s{seed}"
    output = np.load(root / "input" / f"wind{n}_{tag}.npy")
    forecast = np.load(root / "better/forecast" / f"{n}_{seed}_{start}.npy")
    lo = (start - 1980) * 8760
    hours = len(years) * 8760
    assert forecast.shape == (hours + 2, 5) and np.isfinite(forecast).all()
    return SimpleNamespace(
        years=years,
        yearct=len(years),
        n=hours,
        pro=np.ascontiguousarray(output[lo : lo + hours], dtype=float),
        forecast={"conditional": np.ascontiguousarray(forecast, dtype=float)},
    )


def evaluate(task):
    network, seed, start = task
    path = p / "raw" / f"lag_{network}_{seed}_{start}.csv"
    if reuse and path.exists():
        return
    z = profile(network, seed, start)
    rows = []
    for H in (2, 3, 4):
        for f in targets + additional:
            for S, X in offers:
                out = backup.calc(z, H=H, target=f, S=S, X=X, **terms)
                for r in out.values:
                    rows.append([network, seed, r[0], H, f, S, X, *r[1:]])
    np.savetxt(path, rows, header=",".join(cols), delimiter=",", comments="", fmt="%.12g")
    print(path.name, len(rows), flush=True)


if __name__ == "__main__":
    tasks = [(n, s, y) for y in (1992, 2002) for n in (120, 240) for s in seeds]
    with Pool(int(sys.argv[1])) as pool:
        pool.map(evaluate, tasks, chunksize=1)
