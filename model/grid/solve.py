"""Re-solve the electricity LPs and compare with the distributed MW profiles."""

import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from dispatch import dispatch
from losses import network
from power import HERE, INPUT
from profiles import build

CASES = {
    "wind120": ("wind", 120, range(1980, 2018)),
    "wind240": ("wind", 240, range(1980, 2018)),
    "island120": ("island", 120, range(1980, 2018)),
    "loss120": ("loss", 120, range(1980, 2018)),
    "actual120": ("actual", 120, range(2016, 2020)),
    "actual240": ("actual", 240, range(2016, 2020)),
    "site635": ("wind", 635, range(2010, 2018)),
}


def reference(name, year, start, stop):
    if name.startswith("site"):
        first = (year - 2010) * 8760
        path = INPUT / f"{name}_mw_2010_2017.npy"
    elif name.startswith("actual"):
        first = (year - 2016) * 8760 + 24 * (year > 2016)
        path = INPUT / f"{name}_mw.npy"
    else:
        first = (year - 1980) * 8760
        path = INPUT / f"{name}_mw.npy"
    return np.load(path, mmap_mode="r")[first + start : first + stop]


def year_run(job):
    key, year, window, out = job
    case, n, _period = CASES[key]
    start, stop = window or (0, 8784 if case == "actual" and year == 2016 else 8760)
    load, generation, cap, portfolios = build(case, n, year, start, stop)
    if case == "loss":
        solution = network()(load, generation, portfolios[0])
        values = {key: solution[:, 3]}
    else:
        solution = dispatch(n, load, generation, cap, portfolios)
        values = {key: solution[:, 4]}
        if case == "wind" and n != 635:
            values[f"off{n}"] = solution[:, 6]
    outpath = out / f"{key}_{year}_{start}_{stop}.npz"
    results = []
    for name, profile in values.items():
        power = 1000 * profile.clip(0, 0.3)
        errors = abs(power - reference(name, year, start, stop))
        results.append(
            (name, year, start, stop, errors.max(), (errors > 0.002).sum(), power.mean())
        )
        values[name] = power
    if case == "wind" and 2010 <= year <= 2017:
        low = solution[:, 4] < 1e-4 - 1e-12
        records = pd.DataFrame(
            {
                "nodes": n,
                "index": np.flatnonzero(low) + start + 8760 * (year - 2010),
                "headroom_MW": 1000 * solution[low, 1],
                "portfolio_MW": 1000 * solution[low, 3],
            }
        )
        records.to_csv(outpath.with_suffix(".csv"), index=False)
    np.savez_compressed(outpath, **values)
    print(key, year, "max deviation (MW):", max(r[4] for r in results), flush=True)
    return results


def assemble(out):
    inputs = out / "input"
    inputs.mkdir(exist_ok=True)
    restrictions = []
    for key, (case, n, years) in CASES.items():
        series = {}
        for year in years:
            hours = 8784 if case == "actual" and year == 2016 else 8760
            if case == "wind" and 2010 <= year <= 2017:
                restrictions.append(pd.read_csv(out / f"{key}_{year}_0_{hours}.csv"))
            with np.load(out / f"{key}_{year}_0_{hours}.npz") as record:
                for label, values in record.items():
                    series.setdefault(label, []).append(values)
        for label, yearly in series.items():
            power = np.concatenate(yearly)
            if label == "site635":
                np.save(inputs / "site635_mw_2010_2017.npy", power)
            else:
                np.save(inputs / f"{label}_mw.npy", power)
                if label.startswith("wind"):
                    np.save(inputs / f"site{n}_mw_2010_2017.npy", power[-70080:])

    pd.concat(restrictions, ignore_index=True).to_csv(out / "bottlenecks.csv", index=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=HERE / "solves")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="All recorded hours")
    group.add_argument("--case", choices=CASES, help="One model; use --year to limit to one year")
    parser.add_argument("--year", type=int)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.year is not None and (args.case is None or args.year not in CASES[args.case][2]):
        parser.error("Select a valid --case and --year")
    out = args.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    jobs = []
    if not args.all and not args.case:
        # Start at the first window with the most hours below 100 kW.
        # Use a week for wind240 and a day for each remaining case.
        for key, (case, n, years) in CASES.items():
            year = 2018 if case == "actual" else 2014
            span = 168 if key == "wind240" else 24
            profile = reference(key, year, 0, 8760)
            short = profile < 0.1 - 1e-9
            first = int(np.argmax(np.convolve(short.astype(int), np.ones(span), mode="valid")))
            window = (first, first + span)
            jobs.append((key, year, window, out))
    else:
        for key, (case, n, years) in CASES.items():
            if args.case and key != args.case:
                continue
            for year in years:
                if args.year is not None and year != args.year:
                    continue
                jobs.append((key, year, None, out))
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [row for result in pool.map(year_run, jobs) for row in result]
    comparison = pd.DataFrame(
        rows,
        columns=[
            "model",
            "year",
            "start",
            "stop",
            "max_error_MW",
            "hours_above_2kW",
            "mean_power_MW",
        ],
    )
    comparison.to_csv(out / "comparison.csv", index=False)
    if args.all:
        assemble(out)
    if comparison.hours_above_2kW.sum():
        raise SystemExit("Discrepancy above 0.002 MW. Inspect comparison.csv before reuse.")


if __name__ == "__main__":
    main()
