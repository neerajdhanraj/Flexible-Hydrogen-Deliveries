"""Test new equipment histories on existing 2018–19 electricity inputs.

Run after better/forecast.py from research/ using python -B holdout/generate.py.
"""

from pathlib import Path
import os
import sys

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "better"))
import forecast as f

SEEDS = (501, 502, 503, 504, 505)
OUT = here / "fc"
N = 2 * 8760
BEGIN = 37 * 8760  # training years 1980 through 2016
END = BEGIN + N


def replay(net):
    # Identical state, timing and predictors to scenario((net, 2018, 2019)).
    past = f.load(f"wind{net}_mw")[:BEGIN]
    regional = f.load(f"actual{net}_mw")
    assert past.size == BEGIN and regional.size == 35064
    current = regional[-N:]
    observed = np.r_[past, current]
    observed[BEGIN - 6 : BEGIN] = regional[-N - 6 : -N]
    mixes = f.mixes(past)
    estimates = f.analog(observed, mixes, BEGIN, END)
    cut = 9000
    if net == 240:
        changed = observed.copy()
        changed[BEGIN + cut :] = 0.0
        # Forecast row cut + 2 is the start of hour cut, before its observation.
        trial = f.analog(changed, mixes, BEGIN, END)
        np.testing.assert_array_equal(trial[: cut + 3], estimates[: cut + 3])

    histories = {}
    for seed in (42,) + SEEDS:
        prod, diag = f.run(current, seed=seed, year0=2018, details=True)
        forced = diag[:, :, 11]
        failed = np.vstack((np.zeros((BEGIN, 3)), forced))
        prediction = f.predict(estimates, failed, BEGIN, END)
        assert prod.shape == (N,) and prediction.shape == (N + 2, 5)
        assert prod.dtype == prediction.dtype == np.float64
        assert np.all(np.isfinite(prod)) and np.all(np.isfinite(prediction))
        if seed == 42:  # Verify against the existing transfer test before proceeding.
            for suffix, value in (("", prediction), ("_q", prod)):
                old = np.load(f.out / f"{net}_42_2018{suffix}.npy")
                np.testing.assert_array_equal(value, old)
            continue
        if seed == SEEDS[0]:
            failed[BEGIN + cut :] = 1.0 - failed[BEGIN + cut :]
            trial = f.predict(estimates, failed, BEGIN, END)
            np.testing.assert_array_equal(trial[: cut + 3], prediction[: cut + 3])
        histories[seed] = np.packbits(forced.astype(np.uint8)).tobytes()
        np.save(OUT / f"{net}_{seed}_2018_q.npy", prod)
        np.save(OUT / f"{net}_{seed}_2018.npy", prediction)
        print(
            net,
            seed,
            "t/yr",
            round(prod.sum() / 2.0, 2),
            "MAE, lead 2 h (t/h)",
            round(abs(prediction[:N, 2] - prod).mean(), 4),
            flush=True,
        )
    assert len(set(histories.values())) == len(SEEDS)
    return histories


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    snapshots = [replay(net) for net in (240, 120)]
    assert snapshots[0] == snapshots[1]
    print("Reference reproduction, forecast timing and paired outage checks passed.")
