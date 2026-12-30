"""Verify electricity inputs, the 2018 validation and the physical comparisons."""

import numpy as np
import pandas as pd
from power import CASES, DATA, GAP, ROOT, annual, load, sites

OUT = ROOT / "grid" / "results"


def errors():
    series = ["DE_won", "DE_wof", "DE_spv", "DK_won", "DK_wof", "DK_spv"]
    with np.load(DATA / "validation2018.npz") as source:
        residual = (
            pd.DataFrame(
                {key: source[key + "_model"] - source[key + "_delivery"] for key in series}
            )
            * 100
        )
    assert residual.shape == (8760, 6) and np.isfinite(residual).all().all()
    scores = pd.DataFrame({"mae_pp": residual.abs().mean(), "bias_pp": residual.mean()})
    np.testing.assert_array_equal(scores.mae_pp.round(1).values, [3.4, 8.2, 3.6, 6.2, 9.3, 3.0])
    assert round(scores.loc["DE_wof", "bias_pp"], 1) == 4.4
    scores.to_csv(OUT / "weather2018.csv", index_label="series")


def resolutions():
    topology = pd.read_csv(DATA / "nodes635.csv")
    limits = pd.read_csv(DATA / "bottlenecks.csv")
    summary = []
    target = sites(635) < 0.1 - 1e-9
    assert target.sum() == 989
    for n, corridors in [(120, 188), (240, 347), (635, 815)]:
        nodes = pd.read_csv(DATA / f"nodes{n}.csv")
        branches = pd.read_csv(DATA / f"branches{n}.csv")
        assert len(nodes) == n and len(branches) == corridors
        if n == 635:
            assert branches.lines.sum() == 1029
        masses = ["load", "spv", "won", "wof", "fossil", "bio"]
        grouped = topology.groupby(f"z{n}")[masses].sum()
        np.testing.assert_allclose(grouped, nodes[masses], rtol=1e-7, atol=1e-8)
        xy = nodes[["x", "y"]].to_numpy()
        distances = np.linalg.norm((xy - [7.32, 52.48]) * [70, 111], axis=1)
        x = sites(n)
        assert len(x) == 70080
        if n < 635:
            np.testing.assert_array_equal(x, load(f"wind{n}", "mw")[-70080:])
        low = x < 0.1 - 1e-9
        restricted = limits.loc[limits.nodes == n]
        np.testing.assert_array_equal(np.flatnonzero(low), restricted["index"])
        assert (restricted.headroom_MW < 0.1).all() and (restricted.portfolio_MW >= 0.1).all()
        summary.append(
            dict(
                nodes=n,
                nearest_km=distances.min(),
                mean_mw=x.mean(),
                below_100kw=low.sum(),
                joint=(low & target).sum(),
                missed=(~low & target).sum(),
                added=(low & ~target).sum(),
            )
        )
    comparison = pd.DataFrame(summary).set_index("nodes")
    np.testing.assert_array_equal(comparison.joint, [241, 836, 989])
    np.testing.assert_array_equal(comparison.missed, [748, 153, 0])
    np.testing.assert_array_equal(comparison.added, [0, 510, 0])
    np.testing.assert_array_equal(comparison.mean_mw.round(2).values[1:], [231.68, 231.77])
    comparison.to_csv(OUT / "resolutions.csv")


def production():
    gaps = []
    for case in CASES:
        year = 2016 if case.startswith("actual") else 1980
        power = load(case, "mw")
        assert len(power) == (35064 if year == 2016 else 332880)
        assert np.isfinite(power).all() and power.min() >= 0 and power.max() <= 300
        for i, mass in enumerate(annual(load(case))):
            gaps.append(dict(case=case, year=year + i, mass_tonnes=mass))
    df = pd.DataFrame(gaps)
    np.testing.assert_array_equal(
        df.groupby("case", sort=False).mass_tonnes.mean().round(2),
        [1.76, 8.28, 2.60, 9.07, 3.85, 1.65, 3.54, 8.59],
    )
    df.to_csv(OUT / "annual_gap.csv", index=False)

    x = load(variant="mw")
    p = load()
    below = np.flatnonzero(x < 30)
    span = max(np.split(below, np.flatnonzero(np.diff(below) > 1) + 1), key=len)
    assert (len(span), (p[span] > 0).sum(), round(p[span].sum(), 2)) == (30, 8, 2.62)
    assert (p == 0).sum() == 6335 and (p < GAP).sum() == 6341
    assert round((p == 0).sum() * GAP / 38, 3) == 8.278
    assert round(p.sum() / 38000, 2) == 35.63
    no_outage = annual(load(variant="no_outage")).mean()
    block = [annual(np.where(x < minimum, 0, x * 5.6 / 300)).mean() for minimum in (15, 30)]
    np.testing.assert_array_equal(np.round([no_outage, *block], 2), [8.23, 9.70, 15.35])
    diagnostics = pd.read_csv(ROOT / "plant" / "diagnostics.csv")
    variants = diagnostics[diagnostics.profile.eq("wind240")].set_index("variant")
    assert round(variants.loc["base", "equivSEC"], 2) == 53.97
    amounts = variants.loc[["base", "s7", "s23", "s77", "s99"], "Tons15"]
    assert (round(amounts.min(), 2), round(amounts.max(), 2)) == (8.23, 8.29)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    errors()
    resolutions()
    production()
    print("2018 profile errors, network resolution and production checks passed.")
