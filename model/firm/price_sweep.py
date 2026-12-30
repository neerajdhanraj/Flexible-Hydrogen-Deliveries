from pathlib import Path
import sys, time

p = Path(__file__).resolve().parent
sys.path.insert(0, str(p.parent / "value"))
import dispatch as d
import numpy as np
from multiprocessing import Pool

rates = d.rates[1:]
prices = [5, 7.5, 10, 15, 20]
targets = sorted(d.targets + [0.25, 0.375, 0.5625, 0.6875, 0.7875, 0.95, 0.975])


def calc(task):
    net, seed, y, H = task
    file = p / f"raw/{net}_{seed}_{y}_{H}.npz"
    if d.reuse and file.exists():
        return
    t = time.time()
    z = d.profile(net, seed, y)
    data = []
    for w in prices:
        if w == 15:
            continue
        for f in targets:
            for S in rates:
                a = d.backup.calc(z, H=H, target=f, S=S, cap=1, lead=1, v=4, emergency=w - 1)
                for row in a.values:
                    data.append([w, net, seed, row[0], H, f, S, 0.0, *row[1:]])
    np.savez_compressed(file, data=np.array(data), cols=["w"] + d.cols)
    print(task, round(time.time() - t, 1), flush=True)


if __name__ == "__main__":
    tasks = [
        (net, s, y, H)
        for net in [240, 120]
        for H in [2, 3, 4]
        for y in (1992, 2002)
        for s in d.seeds
    ]
    with Pool(int(sys.argv[1])) as pool:
        pool.map(calc, tasks, chunksize=1)
