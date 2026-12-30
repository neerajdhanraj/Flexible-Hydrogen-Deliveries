from model import *
import pandas as pd

dpath = HERE.parent / "input"
diag = []
for tag in [
    "wind240",
    "wind120",
    "actual120",
    "actual240",
    "off120",
    "off240",
    "loss120",
    "island120",
]:
    A = tag.startswith("actual")
    X = np.load(dpath / f"{tag}_mw.npy")
    yrs = 4 if A else 38
    assert X.shape == (35064 if A else 332880,)
    for v in ["base", "no_outage", "s7", "s23", "s77", "s99"] if tag == "wind240" else ["base"]:
        seed = int(v[1:]) if v[1:].isdigit() else 42
        P, D = run(
            X,
            v if seed == 42 else "base",
            leap=A,
            year0=2016 if A else 1980,
            seed=seed,
            details=True,
        )
        E = D[:, :, 1].sum(axis=1)
        assert np.all(E <= X + 1e-8) and np.min(E) >= 0
        assert np.allclose(P, D[:, :, 0].sum(axis=1))
        assert np.max(D[:, :, 8]) < 1 + 1e-9
        assert (P[D[:, :, 9].sum(axis=1) == 3] == 0).all()
        np.save(dpath / f"{tag}_{v}.npy", P)
        row = dict(
            profile=tag,
            variant=v,
            years=yrs,
            potential=P.sum() / yrs,
            Pmin=P.min(),
            Pmax=P.max(),
            zero=(P == 0).sum(),
            zero_mw=(X == 0).sum(),
            equivSEC=E.sum() / P.sum(),
            energy=E.sum() / yrs,
            extra_mw=(X.sum() - E.sum()) / yrs,
            full_load_eq=P.sum() / yrs / 5.6,
            Tons15=np.maximum(0, 30000 / 8760 - 3.375 - P).sum() / yrs,
        )
        for j, n in enumerate(columns):
            row[n + "_y"] = D[:, :, j].sum() / yrs
            for sel, l in [(slice(None, 2), "PEM"), (slice(2, None), "ALK")]:
                row[l + n + "_y"] = D[:, sel, j].sum() / yrs
        diag.append(row)
        print(tag, v, round(row["potential"], 3), row["zero"], round(row["Tons15"], 4), flush=True)
pd.DataFrame(diag).to_csv(HERE / "diagnostics.csv", index=False)
