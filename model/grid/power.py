"""Electricity and physical production profiles used in the grid comparison."""

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
ROOT = HERE.parent
INPUT = ROOT / "input"
CASES = ("wind120", "wind240", "off120", "off240", "loss120", "island120", "actual120", "actual240")
GAP = 30000 / 8760 - 15 * 0.225


def load(case="wind240", variant="base"):
    return np.load(INPUT / f"{case}_{variant}.npy")


def annual(production):
    if len(production) == 38 * 8760:
        starts = np.arange(0, len(production), 8760)
    elif len(production) == 35064:
        starts = np.array([0, 8784, 8784 + 8760, 8784 + 2 * 8760])
    else:
        raise ValueError(f"Unexpected length: {len(production)}")
    return np.add.reduceat(np.maximum(0, GAP - production), starts)


def sites(n):
    return np.load(INPUT / f"site{n}_mw_2010_2017.npy")
