"""Independent checks on guarded orders and physical trajectories. Run python -B verify.py."""

from types import SimpleNamespace
from itertools import product
from collections import defaultdict
import numpy as np
from engine import calc, profile
import sys, functools

if "--credit" in sys.argv:
    calc = functools.partial(calc, user=1.0)

h = 30000 / 8760
caps = [3, 3.375, 4, 5.25, 5.6]
err = defaultdict(float)
peaks = defaultdict(float)
counts = defaultdict(int)
tol = 1e-7


def check(tag, v):
    a = np.max(np.abs(v))
    assert a < tol, (tag, a)
    err[tag] = max(err[tag], a)


def year(p, f):
    return SimpleNamespace(
        pro=np.ascontiguousarray(p, dtype=float),
        fc=np.ascontiguousarray(f, dtype=float),
        n=len(p),
        years=np.array([2017]),
    )


def audit(z, H, theta, S, P, label):
    totals, mat = calc(z, H, theta, S, 0, P, 15, detail=True)
    n, y, b, q, sale, end, account, sq, E, q_next, _, _ = mat.T
    assert np.isfinite(mat).all()
    counts["runs"] += 1
    counts["hours"] += z.n
    counts["years"] += len(z.years)
    counts["positive-control-hours"] += (end > 0).sum()
    # Integrate the two ramp segments, not the controller's closed-form formula.
    start = np.r_[0.0, end[:-1]]
    r = np.where(end > start, 0.05, -0.075)
    duration = (end - start) / r
    assert duration.max() <= 1 + tol and np.abs(end).max() <= S / 1000 + tol
    assert (start * end).min() >= -tol
    cut = np.minimum(0.75, duration)
    split = start + r * cut
    head = cut * (start + split) / 2 + (0.75 - cut) * end
    tail = (duration - cut) * (split + end) / 2 + (0.25 - duration + cut) * end
    actual = head + np.r_[0.0, tail[:-1]]
    check("clock_mass", actual - y)
    check("command_mass", np.cumsum(head + tail) - account)
    check("debt_close", np.cumsum(actual)[8759::8760])
    check(
        "annual_delivery",
        (z.pro + q + E - sale - n - np.diff(b, prepend=0)).reshape(-1, 8760).sum(1) - 30000.0,
    )
    check("end_level", end[8759::8760])
    check(
        "fuel",
        (start**2 + (start + end) ** 2 + end**2) * duration / 6 + (1 - duration) * end**2 - sq,
    )
    assert -tol <= account.min() and account.max() <= 1.2 + tol
    assert np.cumsum(actual).min() >= -tol and np.cumsum(actual).max() <= 1.2 + tol
    stock = 24 * h + np.cumsum(n)
    assert -tol <= stock.min() and stock.max() <= 15 * 171 + tol
    assert n.min() >= -3.375 - tol and n.max() <= 5.6 - h + tol
    for lag in (1, 2):
        assert (n[lag:] * n[:-lag]).min() >= -tol
    db = np.diff(b, prepend=0.0)
    assert -tol <= b.min() and b.max() <= H * h + tol and np.abs(db).max() <= 5.6 + tol
    check("terminal_stores", [b[-1], stock[-1] - 24 * h])
    check("hourly_balance", z.pro + q + E - sale - db - n + actual - h)
    assert q.min() >= -tol and q.max() <= 1 + tol and E.min() >= -tol and sale.min() >= -tol
    check("order_receipt", q[1:] - q_next[:-1])
    # Every issued backup order must work even if output now falls to zero
    # and the refinery takes the maximum permitted repayment in that hour.
    usable = np.minimum(5.6, np.r_[0.0, b[:-1]])
    worst = np.maximum(0, h + S / 1000 + n - q - usable)
    check("worst_case_overrun", np.maximum(worst - P, 0))
    check("actual_overrun", np.maximum(E - P, 0))
    check("residual", np.maximum(h - actual + n - q - usable - z.pro, 0) - E)
    check("peak_aggregate", E.reshape(-1, 8760).max(1) - totals[:, 7])
    peaks[(label, P)] = max(peaks[(label, P)], E.max())
    return mat


def timing(z, H, theta, S, P, mat):
    # Index k+2 is the last issuance available at command time k. Replace all
    # unobserved outputs and all forecasts not yet issued, including at startup.
    kmax = int(np.argmax(mat[:, 8]))
    for k in sorted({-2, -1, 0, 1, kmax, 2048, z.n - 3, z.n - 2, z.n - 1}):
        zz = year(z.pro.copy(), z.fc.copy())
        zz.pro[max(0, k) :] = 5.6 - zz.pro[max(0, k) :]
        zz.fc[k + 3 :] = 5.6 - zz.fc[k + 3 :]
        _, changed = calc(zz, H, theta, S, 0, P, 15, detail=True)
        for col, delay in ((5, 0), (3, 1), (0, 2)):
            m = min(z.n, k + delay + 1)
            if m > 0:
                check("future_leakage", mat[:m, col] - changed[:m, col])
        counts["timing_perturbations"] += 1


if __name__ == "__main__":
    t = np.arange(8760)
    ft = np.arange(-2, 8760)[:, None] + np.arange(5)
    cases = {
        "outage": year(0 * t, 5.6 + 0 * ft),
        "reversed": year(5.6 * ((t // 7) % 2), 5.6 * (1 - (ft // 7) % 2)),
        "withdraw": year(0 * t, 0 * ft),
        "swings": year(5.6 * (t % 2), 4.7 + 0 * ft),
        "120": profile(120, 42, 2017),
        "240": profile(240, 42, 2017),
    }
    for label, z in cases.items():
        for H, S, P in product((2, 3, 4), (0, 100), caps):
            theta = {2: 0.7875, 3: 0.625, 4: 0.5625}[H]
            m = audit(z, H, theta, S, P, label)
            if label in ("reversed", "240") and H == 2 and S == 100:
                timing(z, H, theta, S, P, m)
        print(label, "max emergency load:", [round(peaks[label, p], 8) for p in caps], flush=True)
    z = profile(240, 42, 2002)
    for P in caps:
        audit(z, 2, 0.7875, 100, P, "continuous")
    print("2002-16", [round(peaks["continuous", p], 8) for p in caps])
    print(dict(counts))
    print(dict(err))
