"""Check sample separation, frozen choices and finite-capacity result records."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def verify(root):
    screen = pd.read_csv(root / 'screen_paths.csv')
    train = pd.read_csv(root / 'selection_paths.csv')
    val = pd.read_csv(root / 'validation.csv')
    plans = pd.read_csv(root / 'selected.csv')
    designs = pd.read_csv(root / 'designs.csv')
    selected_menu = pd.read_csv(root / 'selection.csv')
    assert set(screen.design) == set(designs.design)
    assert set(train.design) == set(selected_menu.design)
    assert (screen.groupby(['design','quota','active']).seed.nunique() == 5).all()
    assert (train.groupby(['design','quota','active']).seed.nunique() == 100).all()
    groups = [set(x.seed) for x in (screen, train, val)]
    assert tuple(map(len, groups)) == (5, 100, 300)
    assert not any(groups[i] & groups[j] for i in range(3) for j in range(i))
    assert groups[1] == set(range(2001, 2101))
    assert groups[2] == set(range(3001, 3301))
    assert not val.duplicated(['seed', 'quota', 'active', 'design', 'K']).any()
    assert (val.unmet >= 0).all() and (val.inventory >= 0).all()
    assert (val.need <= val.K + 1.e-7).all()
    assert (val.longest <= val.short_hours).all()
    assert (val.events <= val.short_hours).all()
    assert np.array_equal(val.ok.to_numpy(), ((val.unmet < 1.e-7) & (val.terminal < 1.e-7)).to_numpy())
    for p in plans.itertuples():
        t = train[(train.design == p.design) & (train.active == p.active) & np.isclose(train.quota, p.quota)]
        v = val[(val.design == p.design) & (val.active == p.active) & np.isclose(val.quota, p.quota) & np.isclose(val.K, p.K)]
        assert len(t) == 100 and t.eligible.all()
        assert abs(p.K - t.need.max()) < 1.e-7
        assert len(v) == 300 and set(v.seed) == groups[2]
    print('Verified disjoint samples, selection-only reserve sizes and finite-capacity records.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, required=True)
    verify(parser.parse_args().results)
