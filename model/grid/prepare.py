"""Rebuild compact grid inputs from time-aligned profile tables.

The inputs to this step are documented in README.md. All model runs use the
packaged outputs, so the original hourly tables are not needed at run time.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from power import DATA

AREAS = ["DE_50hertz", "DE_tennet", "DE_amprion", "DE_transnetbw"]
TECHNOLOGIES = [("won", "wind_onshore"), ("wof", "wind_offshore"), ("spv", "solar")]


def load(path):
    table = pd.read_csv(path, index_col=0, parse_dates=True)
    if table.index.tz:
        table.index = table.index.tz_convert(None)
    if not table.index.is_unique or not table.index.is_monotonic_increasing:
        raise ValueError(f"Check timestamps in {path}")
    return table


def weather(base, out):
    history = load(base / "history.csv.gz")
    wind = load(base / "de.csv.gz")
    dk = load(base / "hourly.csv.gz")
    dates = pd.date_range("1980", "2018", freq="h", inclusive="left")
    dates = dates[~((dates.month == 2) & (dates.day == 29))]
    assert len(dates) == 332880
    assert all(x.index.equals(dates) for x in [history, wind, dk])
    fields = dict(DE_load=history.load, DE_spv=history.spv)
    for key in ["DK_load", "DK_spv", "DK1_won", "DK1_wof", "DK2_won", "DK2_wof"]:
        fields[key] = dk[key]
    fields.update({name: wind[name] for name in wind if name.startswith("DE")})
    for key, series in fields.items():
        x = series.to_numpy()
        v = np.rint(x * 1e6).astype(np.int32)
        np.testing.assert_array_equal(v / 1e6, x)
        fields[key] = v
    np.savez_compressed(out / "weather.npz", **fields)


def offshore_capacity(index):
    capacities = load(DATA / "offshore.csv").capacity_mw
    return np.interp(index.as_unit("ns").asi8, capacities.index.as_unit("ns").asi8, capacities)


def replay(base, out):
    dates = pd.date_range("2016", "2020", freq="h", inclusive="left")
    g = load(base / "de_actual.csv.gz").loc[dates]
    d = load(base / "danish.csv.gz").loc[dates]
    cap = load(base / "capacities.csv").reindex(dates, method="ffill")
    limits = load(base / "ntc.csv.gz").loc[dates]
    links = ["DK1_to_DE", "DK2_to_DE", "DK2_to_DK1", "DE_to_DK1", "DE_to_DK2", "DK1_to_DK2"]
    columns = {"ntc": limits[links].values / 1000}
    for zone in AREAS:
        columns[zone + "_load"] = g[zone + "_load"].values / 1000
    for short, name in TECHNOLOGIES:
        areas = AREAS[:2] if short == "wof" else AREAS
        raw = g[[a + "_" + short for a in areas]].values
        capacity = (
            offshore_capacity(dates)
            if short == "wof"
            else g[f"DE_{name}_capacity"].interpolate().bfill().values
        )
        denom = np.maximum(capacity, raw.sum(axis=1))
        for j, area in enumerate(areas):
            columns[area + "_" + short] = raw[:, j] / denom
    for zone in ["DK1", "DK2"]:
        columns[zone + "_load"] = d[zone + "_load"].values / 1000
        for short, _ in TECHNOLOGIES:
            key = zone + "_" + short
            columns[key] = (d[key] / cap[key]).clip(0, 1).values
    for v in columns.values():
        assert np.isfinite(v).all() and v.min() >= 0
    np.savez_compressed(out / "replay.npz", **columns)


def validation(base, profiles, out):
    dates = pd.date_range("2018", "2019", freq="h", inclusive="left")
    de = load(profiles / "de2018.csv.gz").loc[dates]
    dk = load(profiles / "test2018.csv.gz").loc[dates]
    obs = load(profiles / "obs.csv.gz").loc[dates]
    actual = load(base / "danish.csv.gz").loc[dates]
    cap = load(base / "capacities.csv").reindex(dates, method="ffill")
    shares = pd.read_csv(DATA / "nodes240.csv").merge(pd.read_csv(DATA / "map240.csv"), on="region")
    columns = {}
    for short, name in TECHNOLOGIES:
        if short != "spv":
            weights = shares.groupby(short + "_zone")[short].sum()
            cf = de[weights.index] @ weights
        else:
            cf = de[short]
        capacity = offshore_capacity(dates) if short == "wof" else obs[f"DE_{name}_capacity"]
        columns["DE_" + short + "_model"] = cf.to_numpy()
        columns["DE_" + short + "_delivery"] = (
            obs[f"DE_{name}_generation_actual"] / capacity
        ).to_numpy()
        zones = [f"DK{i}_{short}" for i in [1, 2]]
        simulated = pd.DataFrame({k: dk["DK_spv" if short == "spv" else k] for k in zones})
        columns["DK_" + short + "_model"] = (
            (simulated * cap[zones]).sum(axis=1) / cap[zones].sum(axis=1)
        ).to_numpy()
        columns["DK_" + short + "_delivery"] = (
            actual[zones].sum(axis=1) / cap[zones].sum(axis=1)
        ).to_numpy()
    assert all(np.isfinite(v).all() for v in columns.values())
    np.savez_compressed(out / "validation2018.npz", **columns)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing data/ and weather/ tables")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    args.destination.mkdir(exist_ok=True, parents=True)
    replay(args.source / "data", args.destination)
    validation(args.source / "data", args.source / "weather", args.destination)
    weather(args.source / "data", args.destination)
