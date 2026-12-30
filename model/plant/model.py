"""Dispatch of three modular trains. Requires Python 3, NumPy and a C++17 compiler."""

from pathlib import Path
import os, subprocess, ctypes as ct, tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE / "electrolysis.cpp"
variants = ("base", "fast", "slow", "no_outage", "train", "alk_first", "flat_curve", "alk_matched")
columns = (
    "H2",
    "MW_used",
    "startup",
    "standby",
    "cold",
    "warm",
    "held",
    "active",
    "load",
    "outage",
    "maintenance",
    "forced",
)


def load():
    with tempfile.TemporaryDirectory() as td:
        dll = os.path.join(td, "dispatch.so")
        subprocess.run(
            [
                os.environ.get("CXX", "g++"),
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-shared",
                str(SRC),
                "-o",
                dll,
            ],
            check=True,
        )
        f = ct.CDLL(dll).simulate
        f.argtypes = [
            ct.c_void_p,
            ct.c_int,
            ct.c_int,
            ct.c_bool,
            ct.c_uint,
            ct.c_int,
            ct.c_void_p,
            ct.c_void_p,
        ]
        f.restype = None
        return f


sim = load()


def run(power_mw, variant="base", *, year0=1980, leap=False, seed=42, details=False):
    """MW site ceiling series starting 1 Jan, contiguous; return allocated t/h."""
    x = np.ascontiguousarray(power_mw, dtype="float64")
    if x.ndim != 1 or not np.isfinite(x).all() or x.min() < -1e-5 or x.max() > 300.0001:
        raise ValueError("expected finite [0,300] MW hourly sequence")
    x = x.clip(0, 300)
    if variant == "linear":
        return x * (5.6 / 300.0)
    y = np.empty_like(x)
    d = np.empty((len(x), 3, len(columns))) if details else None
    sim(
        x.ctypes.data,
        len(x),
        year0,
        leap,
        seed,
        variants.index(variant),
        y.ctypes.data,
        d.ctypes.data if details else None,
    )
    if not (y.min() >= 0.0 and y.max() <= 5.6 + 1e-9):
        raise ValueError("production bounds failed")
    return (y, d) if details else y
