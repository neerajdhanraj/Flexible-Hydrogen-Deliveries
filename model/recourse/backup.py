"""Rolling refinery response with a capped, optionally advance-booked balancing source.

Run g++ -O3 -std=c++17 -shared -fPIC rolling.cpp -o rolling.so here first.
Quantities in tonnes, rates in tonnes per hour unless indicated otherwise.
"""

from pathlib import Path
import ctypes as c
import numpy as np
import pandas as pd

lib = c.CDLL(str(Path(__file__).resolve().with_name("rolling.so")))
arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
lib.dispatch_capped.argtypes = [c.c_int, arr, arr, arr, arr, c.c_void_p]
lib.dispatch_capped.restype = c.c_int
h = 30000 / 8760
annual_columns = [
    "backup",
    "supplement",
    "spill",
    "injected",
    "act",
    "square",
    "peak",
    "peak_residual",
    "short_hours",
    "debt",
    "hrs_backup",
    "peak_total",
]
hourly_columns = [
    "cavern",
    "offset",
    "buffer",
    "backup",
    "spill",
    "deviation",
    "debt",
    "square",
    "supplement",
    "next_purchase",
]


def calc(
    z,
    S=0,
    H=4,
    target=0.875,
    cap=1.0,
    lead=1,
    emergency=20.0,
    v=5.0,
    a=0.50,
    gas=500.0,
    kappa=0.5,
    t=15,
    b=15,
    X=0,
    base=0.4,
    up=50,
    dn=75,
    levels=2,
    forecast="conditional",
    details=False,
):
    """S and X in kg/h, slopes in kg/h per hour, t in minutes, cap in t/h.
    v, emergency and a in EUR/kg; gas in EUR/t. Positive lead requires
    binding scheduling one updating interval before the delivery hour.
    Annual backup excludes residuals. Residuals (supplement) are shortfall
    indicators, priced at emergency for dispatch, not guaranteed deliveries.
    """
    if not (
        0 <= target <= 1
        and H >= 0
        and cap >= 0
        and lead in (0, 1)
        and emergency >= v >= 0
        and a >= 0
        and gas >= 0
        and kappa >= 0
        and 0 <= t <= 60
        and b > 0
        and X >= 0
        and 0 <= S <= 100
        and 0.2 < base < 0.5
        and up > 0
        and dn > 0
        and levels >= 1
        and int(levels) == levels
    ):
        raise ValueError("inconsistent dispatch parameters")
    if (
        z.n != 8760 * z.yearct
        or z.forecast[forecast].shape != (z.n + 2, 5)
        or z.pro.shape != (z.n,)
    ):
        raise ValueError("invalid forecast or output dimensions")
    par = np.array(
        [
            h,
            b,
            X * 0.001,
            H,
            base,
            S * 0.001,
            up * 0.001,
            dn * 0.001,
            t / 60,
            v,
            a,
            kappa / 0.5 * gas,
            levels,
            target,
            cap,
            lead,
            emergency,
        ],
        float,
    )
    out = np.zeros((z.yearct, len(annual_columns)))
    data = np.empty((z.n, len(hourly_columns)), float) if details else None
    code = lib.dispatch_capped(
        z.n, z.pro, z.forecast[forecast], par, out, data.ctypes.data if details else None
    )
    if code:
        raise ValueError((par.tolist(), code))
    if not (
        np.isfinite(out).all()
        and abs(out[:, 0].sum() + out[:, 1].sum() - out[:, 2].sum() + z.pro.sum() - z.n * h) < 1e-5
    ):
        raise ValueError("record mass balance failed")
    m = pd.DataFrame(out, columns=annual_columns)
    m.insert(0, "year", z.years)
    return (m, data) if details else m
