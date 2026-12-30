"""Audit hourly transitions against independent module-set and energy calculations."""

from model import *


def audit(p, variant="base", seed=42, leap=False, year0=1980):
    y, d = run(p, variant, seed=seed, leap=leap, year0=year0, details=True)
    r = np.array([2.0, 2.0, 10.0]) if variant != "train" else np.full(3, 100.0)
    q = np.array([1.8, 1.8, 2.0]) * r / 100.0
    m = np.array([0.05, 0.05, 0.20])
    c = np.array([5.0, 5.0, 20.0])
    w = np.array([0.5, 0.5, 1.0])
    if variant == "slow":
        m = np.array([0.10, 0.10, 0.30])
        c = np.array([15.0, 15.0, 60.0])
    if variant == "fast":
        m[-1] = 0.15
        c[:] = 0
        w[:] = 0
    h, energy, start, aux, Nc, Nw, hold, n, x, off, plan, failed = d.transpose(2, 0, 1)
    before = np.vstack([np.zeros(3), n[:-1]])
    hot = np.vstack([np.zeros(3), hold[:-1]])
    assert (Nw <= hot).all()
    assert (hold <= np.maximum(0, before - n)).all()
    assert ((n + hold) * r <= 100.0).all()
    assert (x[n == 0] == 0).all()
    assert ((x + 1.0e-8 >= m) | (n == 0)).all() and x.max() <= 1.0 + 1e-8
    assert ((n + hold)[off.astype(bool)] == 0).all()
    assert np.array_equal(off.astype(bool), (plan + failed) > 0)
    assert np.array_equal(Nw + Nc, np.maximum(0, n - before))
    assert np.array_equal(Nw, np.minimum(hot, (n - before).clip(min=0)))
    assert np.allclose(aux, 0.015 * hold * r)
    lost = (Nc * c + Nw * w) / 60.0
    assert np.allclose(start, lost * m * r)
    assert np.allclose(energy, r * (m * lost + x * (n - lost)) + 0.015 * hold * r)
    assert (np.sum(energy, axis=1) <= p + 1e-8).all()
    assert (np.sum(n * x * r + aux, axis=1) <= p + 1e-8).all()
    v = x.copy()
    if variant != "flat_curve":
        for i in range(3):
            v[:, i] = np.interp(x[:, i], [0, m[i], 0.5, 1], [0, 0.85 * m[i], 0.52, 1])
    assert np.allclose(h, (n - lost) * v * q)
    assert np.allclose(h.sum(axis=1), y)
    return len(y)


def main():
    # Nominal limits, isolated starts, one-hour warm standby and repeated shutdowns.
    p = np.array(
        [
            0,
            0.099,
            0.1,
            2,
            0.03,
            2,
            0.0,
            300.0,
            300.0,
            201.9999,
            202.0,
            200.0,
            201.99,
            200.15,
            225.0,
            150.0,
            50.0,
            300.0,
            0.0,
            5.0,
        ]
    )
    y = run(p, variant="no_outage")
    assert y[0] == y[1] == y[4] == 0 and y[2] > 0
    assert np.isclose(y[5], 0.036 * (1 - 0.5 / 60.0)) and np.isclose(y[8], 5.6)
    assert all(audit(p, variant=v) == len(p) for v in variants)
    nr = 0
    for name in ("wind240", "wind120", "actual240", "actual120"):
        x = np.load(HERE.parent / "input" / f"{name}_mw.npy")
        for variant in variants if name == "wind240" else ("base",):
            k = name.startswith("actual")
            nr += audit(x, variant=variant, year0=2016 if k else 1980, leap=k)
    print(f"Independent checks of {nr} hourly site states passed.")


if __name__ == "__main__":
    main()
