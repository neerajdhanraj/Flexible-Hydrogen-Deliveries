"""Parameters: kg/h service offers, gross EUR/kg, hourly flows in tonnes."""

import numpy as np, pandas as pd, ctypes as c, sys, time
from pathlib import Path
from multiprocessing import Pool
from types import SimpleNamespace

p = Path(__file__).resolve().parent
sys.path.insert(0, str(p.parent / "value"))
import dispatch as d

h = d.h
seeds = d.seeds
targets = sorted(d.targets + [0.25, 0.375, 0.5625, 0.6875, 0.7875, 0.95, 0.975])
lib = c.CDLL(str(p / "secure.so"))
ar = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
lib.dispatch_capped.argtypes = [c.c_int, ar, ar, ar, ar, c.c_void_p]
lib.dispatch_capped.restype = c.c_int
cols = d.backup.annual_columns + ["gap", "breaches", "cuts", "extra", "reduced", "err"]


def profile(n, s, y):
    path = p.parent / ("holdout/fc" if s > 500 else "better/forecast")
    stem = str(path / f"{n}_{s}_{y}")
    fc = np.ascontiguousarray(np.load(stem + ".npy"), float)
    if y in [2018, 2010]:
        pro = np.load(stem + "_q.npy")
    else:
        tag = "base" if s == 42 else "s" + str(s)
        begin = (y - 1980) * 8760
        pro = np.load(p.parent / f"input/wind{n}_{tag}.npy")[begin : begin + len(fc) - 2]
    assert len(pro) == len(fc) - 2 and len(pro) % 8760 == 0
    return SimpleNamespace(
        pro=np.ascontiguousarray(pro, float),
        fc=fc,
        n=len(pro),
        years=np.arange(y, y + len(pro) // 8760),
    )


def calc(z, H, f, S, X, P, w=15, detail=False, user=None):
    if user is None:
        user = float(P < h + 0.1)
    par = np.array(
        [
            h,
            15,
            X / 1000,
            H,
            0.4,
            S / 1000,
            0.05,
            0.075,
            0.25,
            4,
            0.5,
            500,
            2,
            f,
            1,
            1,
            w - 1,
            P,
            user,
        ]
    )
    out = np.zeros((len(z.years), 18))
    mat = np.empty((z.n, 12)) if detail else None
    rc = lib.dispatch_capped(z.n, z.pro, z.fc, par, out, mat.ctypes.data if detail else None)
    if rc:
        raise ArithmeticError((rc, H, f, S, X, P, w))
    assert abs(out[:, 0].sum() + out[:, 1].sum() - out[:, 2].sum() + z.pro.sum() - z.n * h) < 1e-5
    return (out, mat) if detail else out


offers = [(f, S, X) for f in targets for S, X in d.offers]
