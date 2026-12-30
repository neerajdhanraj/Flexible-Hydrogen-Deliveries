"""Sensitivity to continuous renewals, restoring cavern inventory and a lost booking."""

import os, sys, subprocess

for v in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[v] = "1"
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "secure"))
from choices import *

Y = 8760
FIVE = 5


def build():
    src = here.parent / "secure/secure.cpp"
    so = here / "bookings.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-shared",
            "-DANNUAL_BOOKING",
            str(src),
            "-o",
            str(so),
        ],
        check=True,
    )


if __name__ == "__main__":
    build()
alt = c.CDLL(str(here / "bookings.so"))
alt.dispatch_capped.argtypes = lib.dispatch_capped.argtypes
alt.dispatch_capped.restype = c.c_int


def replay(z, H, f, S, X, P, mode, loss=-1, detail=False, offset=FIVE):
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
            14,
            P,
            1,
            mode,
            loss,
            offset,
        ],
        float,
    )
    out = np.zeros((len(z.years), 18))
    d = np.empty((z.n, 12)) if detail else None
    rc = alt.dispatch_capped(z.n, z.pro, z.fc, par, out, d.ctypes.data if detail else None)
    if rc:
        raise ValueError((rc, z.years[0], H, f, S, X, P, mode, loss))
    assert abs(out[:, 0].sum() + out[:, 1].sum() - out[:, 2].sum() + z.pro.sum() - z.n * h) < 1e-5
    assert out[:, 7].max() <= P + 1.0e-7
    if not detail:
        return out
    stock = 24 * h + np.cumsum(d[:, 0])
    if mode:
        for m in range(1, len(z.years)):
            target = 0 if mode == 3 or (mode == 2 and m in [loss, loss + 1]) else 24 * h
            assert abs(stock[m * Y + offset - 1] - target) < 1e-7
    if mode in [2, 4]:
        gap = slice(loss * Y + offset, (loss + 1) * Y + offset)
        assert abs(d[gap, 0]).max() == 0.0
    assert abs(stock[-1] - 24 * h) < 1e-7
    assert (
        np.max(
            np.abs(
                z.pro
                + d[:, 3]
                + d[:, 8]
                - d[:, 0]
                - h
                + d[:, 1]
                - d[:, 4]
                - np.diff(np.r_[0, d[:, 2]])
            )
        )
        < 1e-7
    )
    return out, d


def fit(s):
    z = profile(240, s, 1992)
    runs = np.array([replay(z, 2, f, S, X, 5.25, 1) for f, S, X in menu[order]])
    return runs


if __name__ == "__main__":
    if len(sys.argv) > 1:
        with Pool(int(sys.argv[1])) as pool:
            run = np.stack(pool.map(fit, sorted(seeds)), axis=2)
        f, S, X = menu[order].T
        cost = annual(run, S[:, None, None], X[:, None, None], 15).mean((1, 2))
        df = pd.DataFrame(dict(theta=f, S=S, X=X, cost=cost, peak=run[..., 7].max((1, 2))))
        df.to_csv(here / "annual_selection.csv", index=False)
        print(df.loc[[np.argmin(np.where(S == 0, cost, np.inf)), cost.argmin()]])
