"""Full-credit joint selection at 240 nodes, H=2 h and P=5.25 t/h."""

from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "secure"))
from choices import *

cases = [
    (15, 50, 75),
    (0, 50, 75),
    (30, 50, 75),
    (45, 50, 75),
    (15, 25, 50),
    (15, 100, 100),
    (15, 50, 300.0 / 7),
    (15, 300.0 / 7, 300.0 / 7),
]
options = menu[order]
P = 5.25


def solve(z, opt, shape):
    f, S, X = opt
    t, up, dn = shape
    pars = np.array(
        [
            h,
            15,
            X / 1000,
            2,
            0.4,
            S / 1000,
            up / 1000,
            dn / 1000,
            t / 60,
            4,
            0.5,
            500,
            2,
            f,
            1,
            1,
            14,
            P,
            1.0,
        ]
    )
    out = np.zeros((len(z.years), 18))
    rc = lib.dispatch_capped(z.n, z.pro, z.fc, pars, out, None)
    if rc:
        raise ArithmeticError((rc, opt, shape))
    assert abs(out[:, 0].sum() + out[:, 1].sum() - out[:, 2].sum() + z.pro.sum() - z.n * h) < 1.0e-5
    assert out[:, 7].max() <= P + 1.0e-7 and out[:, 17].max() < 1e-7
    return out


def worker(task):
    i, s = task
    z = profile(240, s, 1992)
    file = here / f"run/{i}_{s}.npz"
    if file.exists():
        return
    x = np.array([solve(z, u, cases[i]) for u in options])
    if i == 0:
        previous = np.load(here.parent / f"fullcredit/raw/5.25_2_240_{s}_15.npz")
        np.testing.assert_allclose(previous["out"][order], x, rtol=0, atol=1.0e-7)
    np.savez_compressed(file, out=x, offers=options, shape=cases[i])
    print(cases[i], s, flush=True)


if __name__ == "__main__":
    (here / "run").mkdir(exist_ok=True)
    with Pool(int(sys.argv[1])) as pool:
        pool.map(worker, [(i, s) for i in range(len(cases)) for s in sorted(seeds)], chunksize=1)
