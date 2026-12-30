"""Lagged grid MW, conditional equipment failure, scheduled maintenance. Run: python better/forecast.py"""

from pathlib import Path
import os, sys

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np
import pandas as pd
from multiprocessing import Pool

folder = Path(__file__).resolve().parent
root = folder.parent
out = folder / "forecast"
out.mkdir(exist_ok=True)
sys.path[:0] = [str(root / "plant"), str(root / "mod")]
from model import run
from run import Horizon, annual

seeds = [42, 7, 23, 77, 99]


def load(name):
    return np.load(root / "input" / (name + ".npy"))


def mixes(mw):
    # Uninterrupted availability of 1P, 2P, 1A, 1P+1A, 2P+1A.
    # To compute A and P+A feed the missing leading PEM trains their full MW
    # exogenously and exclude their output. These each reserve 100 MW, even at startup.
    _, d = run(mw, "no_outage", details=True)
    q = d[:, :, 0]
    ans = np.column_stack([q[:, 0], q[:, :2].sum(1), q[:, 2], q[:, 1:].sum(1), q.sum(1)])
    del q, d
    for i in [1, 2]:
        _, d = run(np.minimum(mw + i * 100.0, 300.0), "no_outage", details=True)
        ans[:, 4 - i] = d[:, i:, 0].sum(1)
        del d
    return ans


def analog(x, q, beg, end):
    ix = np.arange(4, beg - 6)
    io = np.arange(beg - 2, end)
    i = np.r_[ix, io]
    level = np.clip(np.floor(x[i - 1] / 15.0 + 0.5).astype(int), 0, 20)
    change = np.digitize(x[i - 1] - x[i - 2], [-30, -5, 5, 30])
    earlier = np.digitize(x[i - 1] - x[i - 4], [-30, 30])
    ans = np.empty((len(io), 5, 5))
    for j in range(5):
        t = i + j
        season = (annual[t % 8760] + 1) % 12 // 3
        cell = level
        avg = np.broadcast_to(q[ix + j].mean(axis=0), (len(i), 5))
        assert (ix + j).max() < beg - 2
        for feature, radix in [(0, 1), (t % 24, 24), (change, 5), (season, 4), (earlier, 3)]:
            cell = cell * radix + feature
            n = int(cell.max()) + 1
            c = cell[: len(ix)]
            count = np.bincount(c, minlength=n)
            sums = np.column_stack([np.bincount(c, q[ix + j, k], minlength=n) for k in range(5)])
            avg = (sums[cell] + 8 * avg) / (count[cell, None] + 8)
        ans[:, j] = avg[len(ix) :]
    return ans


def predict(hist, failed, beg, end):
    times = np.arange(beg - 2, end)
    steps = np.arange(1, 6)
    days = ((times[:, None] + steps - 1) % 8760) // 24 + 1
    p = 0.03 / 0.97 / 24
    retain = (1 - p - 1 / 24) ** steps
    eta = []
    for j, d in enumerate((122, 166, 210)):
        u = 0.97 + (0.03 - failed[times - 1, j, None]) * retain
        eta.append(np.where((days >= d) & (days < d + 15), 0.0, u))
    a, b, w = eta
    p0 = (1 - a) * (1 - b)
    p2 = a * b
    p1 = a * (1 - b) + (1 - a) * b
    m = hist
    fc = (1 - w) * (p1 * m[:, :, 0] + p2 * m[:, :, 1]) + w * (
        p0 * m[:, :, 2] + p1 * m[:, :, 3] + p2 * m[:, :, 4]
    )
    assert np.isfinite(fc).all() and 0 <= fc.min() <= fc.max() <= 5.6 + 1e-9
    return np.ascontiguousarray(fc)


def scenario(arg):
    n, first, last = arg
    beg = (min(first, 2017) - 1980) * 8760
    end = beg + (last + 1 - first) * 8760
    base = 240 if first == 2010 else n
    past = load(f"wind{base}_mw")[:beg]
    if first == 2018:
        record = load(f"actual{n}_mw")
        new = record[-17520:]
    elif first == 2010:
        new = load(f"site{n}_mw_2010_2017")
    else:
        new = load(f"wind{n}_mw")[beg:end]
    x = np.r_[past, new]
    q = mixes(past)
    if first == 2018:
        x[beg - 6 : beg] = record[-17526:-17520]
    h = analog(x, q, beg, end)
    if n == 240 and first == 1992:
        # Future measured MW cannot affect prior or contemporaneous issues.
        demo = x.copy()
        k = beg + 1000
        demo[k:] = 0.0
        np.testing.assert_array_equal(analog(demo, q, beg, end)[:1003], h[:1003])
    rows = []
    for seed in seeds:
        tag = "base" if seed == 42 else f"s{seed}"
        if first in (2010, 2018):
            current, d = run(new, seed=seed, year0=first, details=True)
            prod = np.r_[load(f"wind{base}_{tag}")[:beg], current]
            if first == 2010:
                _, f = run(past, seed=seed, details=True)
                failed = np.r_[f[:, :, 11], d[:, :, 11]]
                del f
            else:
                failed = np.r_[np.zeros((beg, 3)), d[:, :, 11]]
            del d
            np.save(out / f"{n}_{seed}_{first}_q.npy", current)
        else:
            prod, d = run(x, seed=seed, details=True)
            failed = d[:, :, 11].copy()
            del d
            np.testing.assert_allclose(prod, load(f"wind{n}_{tag}")[:end], rtol=0, atol=1.0e-12)
        pred = predict(h, failed, beg, end)
        if n == 240 and first == 1992 and seed == 42:
            ff = failed.copy()
            ff[k:] = 1.0
            np.testing.assert_array_equal(predict(h, ff, beg, end)[:1003], pred[:1003])
        path = out / f"{n}_{seed}_{first}.npy"
        temp = out / f"temp_{path.name}"
        np.save(temp, pred)
        temp.replace(path)
        y0 = min(first, 2017)
        ref = Horizon(prod, y0, y0 + last - first)
        for model, fc in [
            ("status", pred),
            ("prior", ref.forecast["conditional"]),
            ("persist", ref.forecast["persist"]),
        ]:
            for j in range(5):
                k0 = max(0, 2 - j)
                upper = end - beg + 2 - j
                ix = np.arange(k0, upper)
                actual = prod[ix + beg - 2 + j]
                error = fc[ix, j] - actual
                rows.append(
                    dict(
                        net=n,
                        seed=seed,
                        first=first,
                        last=last,
                        lead=j,
                        model=model,
                        mean=error.mean(),
                        mae=np.abs(error).mean(),
                        rmse=np.sqrt(np.mean(error**2)),
                        n=len(error),
                        over=np.maximum(error, 0).mean(),
                    )
                )
        print(path.name, "ok", flush=True)
    return rows


if __name__ == "__main__":
    cases = [(n, y, z) for y, z in [(1992, 2001), (2002, 2016), (2017, 2017)] for n in [240, 120]]
    cases.extend((n, 2010, 2017) for n in (240, 120, 635))
    cases.extend((n, 2018, 2019) for n in (240, 120))
    with Pool(min(2, int(os.environ.get("H2_JOBS", "4")))) as pool:
        tabs = []
        for vals in pool.imap(scenario, cases):
            tabs.extend(vals)
            table = pd.DataFrame(tabs)
            table.to_csv(out / "metrics.csv", index=False)
    print(
        table.query("lead==2")
        .groupby(["first", "net", "model"])[["mae", "rmse", "mean"]]
        .mean()
        .round(5)
    )
