"""Reselect on training weights, then evaluate only the contracts selected there."""

from choices import *
import os

sys.path.insert(0, str(p.parent / "resample"))
from benchmark import weights as samples

first, later = samples()
decision = pd.read_csv(p.parent / "resample/margins.csv")


def evaltask(task):
    P, H, n, w = task
    fname = p / f"eval/{P:g}_{H}_{n}_{w}.npz"
    runs = tensor(*task)
    if runs is None or (d.reuse and fname.exists()):
        return
    tic = time.time()
    f, S, X = menu[order].T
    # all candidate runs at selection must be feasible
    peak = runs[..., 7].max((1, 2))
    assert peak.max() <= P + 1e-7, (task, peak.max())
    cost = annual(runs, S[:, None, None], X[:, None, None], w)
    fit = cost.mean((1, 2))
    ii = np.argmin(np.where(S == 0, fit, np.inf))
    jj = fit.argmin()

    def same(idx):
        return np.where((S == 0) & (X == 0) & (f == f[idx]))[0][0]

    bs = n == 240 and (P in (5.25, 4, 5.6) or (P == 3.375 and H == 2))
    if bs:
        allfit = first @ cost.reshape(len(f), -1).T
        fx = np.argmin(np.where(S[None, :] == 0, allfit, np.inf), axis=1)
        flex = np.argmin(allfit, axis=1)
        common = np.array([same(j) for j in flex])
        selected = np.array([fx, flex, common])
        del allfit
    else:
        selected = np.empty((3, 0), int)
    oi = np.array([ii, jj, same(jj)])
    use = np.unique(np.r_[oi, selected.ravel()])
    tests = []
    for seed in sorted(seeds):
        z = profile(n, seed, 2002)
        tests.append([calc(z, H, f[k], S[k], X[k], P, w) for k in use])
    test = np.stack(tests, axis=2)
    assert test[..., 7].max() <= P + 1.0e-7
    np.savez_compressed(fname, meta=task, use=use, oi=oi, draws=selected, vals=test)
    print(task, len(use), round(time.time() - tic, 1), flush=True)


def listings():
    return [
        (P, H, n, w)
        for w in [15, 5, 20]
        for n in [240, 120]
        for P in [5.25, 4, 5.6, 3.375, 4.5, 5, 3]
        for H in [2, 3, 4]
        if w == 15 or (n == 240 and H == 2 and P in [5.25, 4, 5.6])
    ]


if __name__ == "__main__":
    (p / "eval").mkdir(exist_ok=True)
    with Pool(int(sys.argv[1])) as pool:
        pool.map(evaltask, listings(), chunksize=1)
