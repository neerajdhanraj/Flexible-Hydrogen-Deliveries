"""Convert hourly profile factors to nodal loads, generation and matched portfolios."""

from functools import lru_cache

import numpy as np
import pandas as pd
from power import DATA
from prepare import AREAS


@lru_cache(maxsize=2)
def profiles(replay):
    filename = "replay.npz" if replay else "weather.npz"
    with np.load(DATA / filename) as table:
        return {k: table[k] if replay else table[k] / 1e6 for k in table.files}


def build(case, n, year, start=0, stop=None):
    replay = case == "actual"
    first = 8760 * (year - (2016 if replay else 1980)) + (24 if replay and year > 2016 else 0)
    last = first + 8760 + (24 if replay and year == 2016 else 0)
    if stop is None:
        stop = last - first
    assert 0 <= start < stop <= last - first
    data = {k: v[first + start : first + stop] for k, v in profiles(replay).items()}
    hours = stop - start
    b = pd.read_csv(DATA / f"nodes{n}.csv")
    dk = np.eye(n + 2)[n:]
    ll = []
    ls = []
    gg = [np.ones(hours)]
    gs = [np.r_[b.fossil * 0.85 + b.bio * 0.7, 2.5, 1.4]]

    if replay:
        mapping = pd.read_csv(DATA / f"tso{n}.csv").set_index("region")
        for a in AREAS:
            w = (mapping.area == a) * b.load
            ll.append(data[a + "_load"])
            ls.append(np.r_[w / w.sum(), 0, 0])
        for key, rating in [("won", 90), ("spv", 110), ("wof", 15)]:
            for j, a in enumerate(AREAS[:2] if key == "wof" else AREAS):
                name = a + "_" + key
                w = (
                    b.wof * ((b.x > 11) if j == 0 else (b.x <= 11))
                    if key == "wof"
                    else mapping[name]
                )
                gs.append(np.r_[rating * w / w.sum(), 0, 0])
                gg.append(data[name])
        limits = data["ntc"]
        groups = [slice(1, 5), slice(9, 11), slice(5, 9)]
    else:
        mapping = pd.read_csv(DATA / f"map{n}.csv").set_index("region").loc[b.index]
        ll = [data["DE_load"], data["DK_load"]]
        ls = [np.r_[b.load, 0, 0], 0.6 * dk[0] + 0.4 * dk[1]]
        gg.append(data["DE_spv"])
        gs.append(np.r_[110 * b.spv, 0, 0])
        for key, rating in [("won", 90), ("wof", 15)]:
            zones = mapping[key + "_zone"]
            for zone in zones[b[key] > 0].unique():
                gs.append(np.r_[rating * b[key] * (zones == zone), 0, 0])
                gg.append(data[zone])
        limits = np.tile([1.78, 0.6, 0.6, 1.5, 0.6, 0.6], (hours, 1))
        if case == "island":
            limits[:, [0, 1, 3, 4]] = 0
        groups = [slice(2, 9), slice(9, 12), slice(1, 2)]
    for i, ratings in enumerate([[4, 2, 2.6], [1, 1, 1.4]]):
        prefix = f"DK{i + 1}_"
        if replay:
            ll.append(data[prefix + "load"])
            ls.append(dk[i])
        for key, C in zip(["won", "wof", "spv"], ratings):
            gs.append(C * dk[i])
            gg.append(data["DK_spv" if key == "spv" and not replay else prefix + key])
    shares = np.array(gs)
    hourly = np.column_stack(gg)
    load = np.column_stack(ll) @ np.array(ls)
    generation = hourly @ shares
    assert np.allclose(np.sum(ls, axis=1), 1.0)
    assert np.isfinite(load).all() and np.isfinite(generation).all()
    assert load.min() >= 0 and generation.min() >= -1e-10
    on, off, pv = [(hourly[:, s] @ shares[s]) / r for s, r in zip(groups, [90, 15, 110])]
    if case == "loss":
        mixed = 1.2 * (
            0.25 * hourly[:, 2:9] @ shares[2:9] / 90
            + 0.5 * hourly[:, 9:12] @ shares[9:12] / 15
            + 0.25 * hourly[:, 1:2] @ shares[1:2] / 110
        )
    elif n == 635:
        mixed = 0.3 * on + 0.6 * off + 0.3 * pv
    else:
        mixed = 1.2 * (0.25 * on + 0.50 * off + 0.25 * pv)
    portfolios = [mixed]
    if n != 635 and case in ["wind", "actual"]:
        # Keep the three original assignments in order, including the control
        # combination. HiGHS reuses the last optimal basis across solves.
        portfolios.extend([1.2 * off, 1.2 * (0.5 * on + 0.5 * pv)])
    return load, generation, limits, portfolios
