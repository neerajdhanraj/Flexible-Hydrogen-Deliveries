"""Recreate and cross-check all ten matched profiles; save only missing ones."""

from pathlib import Path
import numpy as np
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "plant"))
from model import run


def main():
    for nodes in (120, 240):
        p = np.load(ROOT / f"input/wind{nodes}_mw.npy")
        for seed in (42, 7, 23, 77, 99):
            path = (
                ROOT / "input" / ("wind%d_%s.npy" % (nodes, "base" if seed == 42 else "s%d" % seed))
            )
            values = run(p, seed=seed)
            if path.exists():
                np.testing.assert_allclose(np.load(path), values, rtol=0, atol=1.0e-10)
                print("matched", path.name, flush=True)
            else:
                with path.open("xb") as f:
                    np.save(f, values)
                print("saved", path.name, flush=True)


if __name__ == "__main__":
    main()
