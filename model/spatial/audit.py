"""Rebuild forecast and production inputs and test timing at three issue times."""

from pathlib import Path
import sys, os

here = Path(__file__).resolve().parent
root = here.parent
os.environ["TMPDIR"] = str(here)
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
sys.path.insert(0, str(root / "better"))
import forecast as f
import numpy as np

beg = 30 * 8760
end = beg + 8 * 8760
powers = f.load("wind240_mw")[:beg]
mixes = f.mixes(powers)
# Distinct forecast vintages at the first two pre-horizon updates of short
# evaluation plus the first normal issue. Change all current and later data.
tests = [beg + 4 * 8760 + i for i in [-2, -1, 0]]
forced = {}
for seed in f.seeds:
    _, d = f.run(powers, seed=seed, details=True)
    forced[seed] = d[:, :, 11].copy()
    del d
prior = {}
for n in (240, 635, 120):
    mw = f.load(f"site{n}_mw_2010_2017")
    assert len(mw) == end - beg
    x = np.r_[powers, mw]
    estimate = f.analog(x, mixes, beg, end)
    variants = {}
    for cut in tests:
        altered = x.copy()
        altered[cut:] = 300.0 - altered[cut:]
        variants[cut] = f.analog(altered, mixes, beg, end)
        count = cut - beg + 3
        np.testing.assert_array_equal(estimate[:count], variants[cut][:count])
    for seed in f.seeds:
        prod, details = f.run(mw, year0=2010, seed=seed, details=True)
        failed = np.r_[forced[seed], details[:, :, 11]]
        if n == 240:
            prior[seed] = failed
        else:
            np.testing.assert_array_equal(prior[seed], failed)
        prediction = f.predict(estimate, failed, beg, end)
        np.testing.assert_array_equal(prod, np.load(f.out / f"{n}_{seed}_2010_q.npy"))
        np.testing.assert_array_equal(prediction, np.load(f.out / f"{n}_{seed}_2010.npy"))
        for cut in tests:
            ff = failed.copy()
            ff[cut:] = 1.0 - ff[cut:]
            changed = f.predict(variants[cut], ff, beg, end)
            count = cut - beg + 3
            np.testing.assert_array_equal(prediction[:count], changed[:count])
    print("Verified all profiles and three issue times:", n, flush=True)
