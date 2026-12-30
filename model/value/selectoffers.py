"""Annual screening records and fixed-plan paired block intervals."""

from pathlib import Path
import numpy as np
import pandas as pd


def load():
    files = sorted(Path(__file__).with_name("raw").glob("lag_*.csv"))
    if len(files) != 20:
        raise ValueError(f"Expected 20 network-seed-period records, found {len(files)}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def conf(x):
    rng = np.random.default_rng(4321)
    b = ((rng.integers(15, size=(20000, 5, 1)) + np.arange(3)) % 15).reshape(20000, 15)
    c = rng.integers(5, size=(20000, 5))
    y = np.array(x).reshape(15, 5)
    return np.quantile(y[b[:, :, None], c[:, None, :]].mean((1, 2)), [0.025, 0.975])
