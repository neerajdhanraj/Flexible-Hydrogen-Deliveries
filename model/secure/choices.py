from engine import *

trial = ["P", "H", "net", "w"]
menu = np.array(offers)
order = np.lexsort((menu[:, 0], menu[:, 2], menu[:, 1]))


def weights(w):
    return np.array([5000, w * 1000, -1000, 400, 500, 500])


def annual(y, S, X, w):
    return y[..., :6] @ weights(w) + 100 * S + 530.629 * X


def raw(P, H, n, s, w):
    return p / f"raw/{P:g}_{H}_{n}_{s}_{w:g}.npz"


def tensor(P, H, n, w):
    paths = [raw(P, H, n, s, w) for s in sorted(seeds)]
    if not all(z.exists() for z in paths):
        return None
    vals = []
    for z in paths:
        obj = np.load(z)
        assert np.allclose(menu, obj["offer"])
        vals.append(obj["out"])
    return np.stack(vals, axis=2)[order]


def choose(task):
    P, H, n, w = task
    y = tensor(*task)
    if y is None:
        return {}
    f, S, X = menu[order].T
    a = annual(y, S[:, None, None], X[:, None, None], w)
    assert y.shape == (266, 10, 5, 18)
    peak = y[..., 7].max(axis=(1, 2))
    good = peak <= P + 1e-7
    u = a.mean(axis=(1, 2))

    def winner(mask):
        return np.where(good & mask, u, np.inf).argmin()

    i = winner(S == 0)
    j = winner(S >= 0)
    assert good[i] and good[j]
    k = np.flatnonzero((f == f[j]) & (S == 0) & (X == 0))[0]
    fees = np.where(good & (S > 0), 100 + (u[i] - u) / np.where(S > 0, S, 1), -np.inf)
    best = fees.argmax()
    z = dict(
        zip(trial, task),
        eligible=int(good.sum()),
        fitgain=u[i] - u[j],
        fee=fees[best],
        marginal=S[best],
    )
    for name, index in [("fixed", i), ("plan", j), ("same", k)]:
        z.update(
            {
                name + m: b[index]
                for m, b in [("theta", f), ("S", S), ("X", X), ("peak", peak), ("fit", u)]
            }
        )
    return z


def makechoices():
    rows = []
    for H in [2, 3, 4]:
        for n in [120, 240]:
            for P in [3, 3.375, 4, 4.5, 5, 5.25, 5.6]:
                for w in [5, 15, 20]:
                    try:
                        r = choose((P, H, n, w))
                    except (EOFError, ValueError) as err:
                        print("incomplete", err)
                        continue
                    if r:
                        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    z = makechoices()
    print(
        z[
            [
                "P",
                "H",
                "net",
                "w",
                "eligible",
                "planS",
                "planX",
                "plantheta",
                "fixedtheta",
                "fixedX",
                "planpeak",
                "fee",
                "fitgain",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    z.to_csv(p / "choices.csv", index=False)
